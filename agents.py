"""Agents: the learning targets, training in the traffic model, evaluation in the simulator, and the measurements.

    python agents.py evaluate
    python agents.py measure --network newyork --seed 1
    python agents.py train --network newyork --target local --seed 7
"""
import argparse
import copy
import json
import multiprocessing

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from traffic import ROOT, HOUR, DECISION, STEP, PHASES, LANES, NETWORKS, Network, Simulator, load_traffic_model, mlp

WEIGHTS = ROOT / "weights"
RESULTS = ROOT / "results"
TARGETS = ("local", "local_96", "coupled_head", "decoupled_head", "neighborhood_value_sum", "network_value_sum", "neighborhood_reward")
TWO_HEADS = ("local_96", "coupled_head", "decoupled_head")     # local_96 is the control: its second head is never updated
DECISIONS = HOUR // DECISION
VIEW = 10                    # cells of every entering lane that an agent observes, from the stop line
GAMMA = 0.8
REWARD_SCALE = 20
HORIZON = 15                 # decisions in a rollout
UPDATES = 20000
BATCH = 512                  # intersection decisions per update
MEMORY = 200000              # intersection decisions kept
ROLLOUTS_EVERY = 100         # updates between two sets of new rollouts
ROLLOUTS = dict(newyork=13, jinan=48, hangzhou=48)
STEP_SIZE = 3e-4
TARGET_RATE = 0.01
EPSILON_START = 0.5
EPSILON_END = 0.05
HEAD_UNITS = 32              # hidden units of the second head - the value network beside it has 128 - 32
HEAD_STEP_SIZE = 3e-5
MEASURE_EPSILON = 0.05
MEASURE_ROLLOUTS = 64
MEASURE_GENERATIONS = dict(newyork=30, jinan=100, hangzhou=80)
LAG_GENERATIONS = 30         # the slope and the lag profile use the first 30 generations
LAGS = 4


def observe(network, phase, vehicles, stopped):
    """[N, intersections, 12, VIEW, 4]: per cell of every entering lane, the vehicles, the stopped vehicles, the vehicles
    that have green, and the length of the cell."""
    copies = phase.shape[0]
    green = (network.phase_lanes | network.right_turn)[phase].reshape(copies, network.lane_count, 1).float()
    cells = min(VIEW, network.max_cells)
    view = torch.zeros(copies, network.lane_count, VIEW, 4)
    view[:, :, :cells, 0] = vehicles[:, :, :cells]
    view[:, :, :cells, 1] = stopped[:, :, :cells]
    view[:, :, :cells, 2] = vehicles[:, :, :cells] * green
    view[:, :, :cells, 3] = network.cell_size[:, :cells]
    return view.reshape(copies, network.n, LANES, VIEW, 4)


class QNetwork(nn.Module):
    """Value of each phase at an intersection, from its current phase and its view."""

    def __init__(self, hidden=128):
        super().__init__()
        self.layers = mlp(PHASES + LANES * VIEW * 4, PHASES, hidden)

    def forward(self, phase, view):
        view = view.float()
        counts = view[..., :3] / 5
        return self.layers(torch.cat([F.one_hot(phase, PHASES).float(), torch.cat([counts, view[..., 3:]], -1).flatten(-3)], -1))


def combine(value, head):
    """One network whose hidden units are those of value followed by those of head, and whose output is value + head."""
    first, second = value.layers, head.layers
    units = first[0].out_features
    both = QNetwork(units + second[0].out_features)
    with torch.no_grad():
        both.layers[0].weight.copy_(torch.cat([first[0].weight, second[0].weight]))
        both.layers[0].bias.copy_(torch.cat([first[0].bias, second[0].bias]))
        both.layers[2].weight.zero_()
        both.layers[2].weight[:units, :units] = first[2].weight
        both.layers[2].weight[units:, units:] = second[2].weight
        both.layers[2].bias.copy_(torch.cat([first[2].bias, second[2].bias]))
        both.layers[4].weight.copy_(torch.cat([first[4].weight, second[4].weight], 1))
        both.layers[4].bias.copy_(first[4].bias + second[4].bias)
    return both


def agent_file(name, target, seed):
    return WEIGHTS / name / f"{target}_seed{seed}.pt"


def load_agent(name, target, seed):
    agent = QNetwork()
    agent.load_state_dict(torch.load(agent_file(name, target, seed))["weights"])
    return agent.eval()


class Rollouts:
    """Rollouts of the traffic model on one network, started from logged simulator states."""

    def __init__(self, name):
        self.network = Network(name)
        self.model = load_traffic_model()
        # A log holds, every 5 s: "x" vehicles and "s" stopped vehicles per cell, "q" vehicles inside the intersections,
        # "inflow"[:, 1] vehicles that entered from outside; and every 10 s: "phase".
        logs = [np.load(path) for path in sorted((ROOT / "data" / "logs" / name).glob("*.npz"))]
        self.logs = len(logs)
        self.vehicles = torch.stack([torch.as_tensor(log["x"]) for log in logs])
        self.stopped = torch.stack([torch.as_tensor(log["s"]) for log in logs])
        self.in_junction = torch.stack([torch.as_tensor(log["q"]) for log in logs])
        self.phases = torch.stack([torch.as_tensor(log["phase"].astype(np.int64)) for log in logs])
        outside = []
        for log in logs:
            waiting = torch.cumsum(self.network.scheduled - torch.as_tensor(log["inflow"][:, 1].astype(np.float32)), 0)
            outside.append(torch.cat([torch.zeros_like(waiting[:1]), waiting[:-1]], 0).clamp(min=0))
        self.outside = torch.stack(outside)

    def start(self, count, generator):
        """Starts count rollouts from random logged states."""
        self.generator = generator
        torch.randint(1, (1,), generator=generator)      # unused draw that keeps the random stream of the paper's runs
        log = torch.randint(self.logs, (count,), generator=generator)
        self.first = torch.randint(DECISIONS - HORIZON, (count,), generator=generator)
        step = self.first * (DECISION // STEP)
        self.state = dict(vehicles=self.vehicles[log, step].float(), stopped=self.stopped[log, step].float(),
                          in_junction=self.in_junction[log, step].float(), outside=self.outside[log, step])
        self.phase = self.phases[log, self.first]

    def observe(self):
        return observe(self.network, self.phase, self.state["vehicles"], self.state["stopped"])

    def decide(self, action, decision):
        """Applies one phase per intersection and returns the rewards, divided by REWARD_SCALE."""
        step = (self.first + decision) * (DECISION // STEP)
        self.state, reward = self.model.decision(self.network, self.state, self.phase, action, step, self.generator)
        self.phase = action
        return reward / REWARD_SCALE


def explore(greedy, epsilon, generator):
    random = torch.rand(greedy.shape, generator=generator) < epsilon
    return torch.where(random, torch.randint(PHASES, greedy.shape, generator=generator), greedy)


class Memory:
    """Ring of whole rollouts: phases and views at HORIZON + 1 moments, actions and rewards of the decisions between them."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.size = 0
        self.position = 0
        self.data = None

    def add(self, phases, views, actions, rewards):
        new = dict(phase=torch.stack(phases, 1), view=torch.stack(views, 1).half(), action=torch.stack(actions, 1), reward=torch.stack(rewards, 1))
        count = len(new["action"])
        if self.data is None:
            self.data = {key: torch.zeros((self.capacity,) + value.shape[1:], dtype=value.dtype) for key, value in new.items()}
        rows = (self.position + torch.arange(count)) % self.capacity
        self.position = (self.position + count) % self.capacity
        self.size = min(self.size + count, self.capacity)
        for key, value in new.items():
            self.data[key][rows] = value

    def sample(self, count, generator):
        """count decisions of a whole network: phases and views at the decision and at the next one [count, 2, n, ...],
        actions and rewards [count, n]."""
        rollout = torch.randint(self.size, (count,), generator=generator)[:, None]
        moment = torch.randint(HORIZON, (count,), generator=generator)[:, None]
        both = moment + torch.arange(2)
        data = self.data
        return data["phase"][rollout, both], data["view"][rollout, both], data["action"][rollout, moment][:, 0], data["reward"][rollout, moment][:, 0]


def train(name, target, seed, updates=UPDATES):
    if agent_file(name, target, seed).exists():
        raise SystemExit(f"{agent_file(name, target, seed)} exists. Move it away to train this agent again.")
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    rollouts = Rollouts(name)
    neighbors = rollouts.network.neighbors
    n = rollouts.network.n
    two_heads = target in TWO_HEADS
    value = QNetwork(128 - HEAD_UNITS if two_heads else 128)
    value_target = copy.deepcopy(value)
    optimizer = torch.optim.Adam(value.parameters(), STEP_SIZE)
    if two_heads:
        head = QNetwork(HEAD_UNITS)
        with torch.no_grad():
            head.layers[4].weight.zero_()
            head.layers[4].bias.zero_()
        head_target = copy.deepcopy(head)
        head_optimizer = torch.optim.Adam(head.parameters(), 0.0 if target == "local_96" else HEAD_STEP_SIZE)
    memory = Memory(MEMORY // (HORIZON * n))
    log = []
    reward_sum = 0.0
    reward_count = 0
    for update in range(updates):
        if update % ROLLOUTS_EVERY == 0:
            epsilon = max(EPSILON_END, EPSILON_START + (EPSILON_END - EPSILON_START) * update / (updates / 2))
            with torch.no_grad():
                rollouts.start(ROLLOUTS[name], generator)
                view = rollouts.observe()
                phases, views, actions, rewards = [rollouts.phase], [view], [], []
                for decision in range(HORIZON):
                    values = value(rollouts.phase, view)
                    if two_heads and target != "decoupled_head":
                        values = values + head(rollouts.phase, view)
                    action = explore(values.argmax(-1), epsilon, generator)
                    reward = rollouts.decide(action, decision)
                    view = rollouts.observe()
                    phases.append(rollouts.phase)
                    views.append(view)
                    actions.append(action)
                    rewards.append(reward)
                    reward_sum += float(reward.sum()) * REWARD_SCALE
                    reward_count += action.numel()
            memory.add(phases, views, actions, rewards)

        phase, view, action, reward = memory.sample(max(1, BATCH // n), generator)
        with torch.no_grad():
            target_values = value_target(phase, view)
            if two_heads and target != "decoupled_head":
                next_phase = (target_values + head_target(phase, view)).argmax(-1)
            else:
                next_phase = target_values.argmax(-1)
            next_value = target_values.gather(-1, next_phase[..., None])[..., 0]
            local = reward + GAMMA * next_value[:, 1]
        estimate = value(phase[:, 0], view[:, 0]).gather(-1, action[..., None])[..., 0]
        if target == "neighborhood_reward":
            loss = ((estimate - (reward + reward @ neighbors.T + GAMMA * next_value[:, 1])) ** 2).mean()
        elif target == "neighborhood_value_sum":
            loss = ((estimate + estimate @ neighbors.T - (local + local @ neighbors.T)) ** 2).mean()
        elif target == "network_value_sum":
            loss = ((estimate.sum(-1) - local.sum(-1)) ** 2).mean()
        else:
            loss = ((estimate - local) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if two_heads:
            with torch.no_grad():
                td_error = local - target_values[:, 0].gather(-1, action[..., None])[..., 0]
                neighbors_td_error = td_error @ neighbors.T
            head_estimate = head(phase[:, 0], view[:, 0]).gather(-1, action[..., None])[..., 0]
            head_loss = ((head_estimate - neighbors_td_error) ** 2).mean()
            head_optimizer.zero_grad()
            head_loss.backward()
            head_optimizer.step()

        with torch.no_grad():
            pairs = [(value_target, value)] + ([(head_target, head)] if two_heads else [])
            for slow, fast in pairs:
                for slow_weight, fast_weight in zip(slow.parameters(), fast.parameters()):
                    slow_weight.mul_(1 - TARGET_RATE).add_(TARGET_RATE * fast_weight)

        if (update + 1) % 1000 == 0 or update + 1 == updates:
            row = dict(update=update + 1, loss=round(float(loss), 5))
            if two_heads:
                row["head_loss"] = round(float(head_loss), 5)
            row["reward"] = round(reward_sum / reward_count, 3)
            row["epsilon"] = round(epsilon, 3)
            log.append(row)
            reward_sum = 0.0
            reward_count = 0
            print(name, target, seed, row, flush=True)

    agent = combine(value, head) if two_heads else value
    agent_file(name, target, seed).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(weights=agent.state_dict(), network=name, target=target, seed=seed, updates=updates, log=log), agent_file(name, target, seed))
    return agent


def run_hour(job):
    """One hour in the simulator under a trained agent."""
    name, target, seed, demand = job
    torch.set_num_threads(1)
    network = Network(name, demand)
    agent = load_agent(name, target, seed)
    simulator = Simulator(network)
    for _ in range(DECISIONS):
        vehicles, stopped = simulator.cells()
        phase = torch.as_tensor(simulator.phase - 1).long()[None]
        view = observe(network, phase, torch.as_tensor(vehicles, dtype=torch.float32)[None], torch.as_tensor(stopped, dtype=torch.float32)[None])
        with torch.no_grad():
            action = agent(phase, view)[0].argmax(-1).numpy()
        simulator.decide(action)
    travel_time, entered = simulator.travel_time()
    log = torch.load(agent_file(name, target, seed))["log"]
    final_loss = float(np.mean([row["loss"] for row in log[-5:]]))
    return dict(network=name, target=target, seed=seed, demand=demand, travel_time=round(travel_time, 2), vehicles_entered=entered,
                vehicles_scheduled=network.trips, final_training_loss=final_loss)


def evaluate(workers):
    """Travel time of every stored agent on every demand of its network, and the statistics of the travel-time table."""
    jobs = []
    for name, files in NETWORKS.items():
        for target in TARGETS:
            seeds = sorted(int(path.stem.split("seed")[1]) for path in (WEIGHTS / name).glob(f"{target}_seed*.pt"))
            jobs += [(name, target, seed, demand) for seed in seeds for demand in files["demands"]]
    with multiprocessing.get_context("fork").Pool(workers, maxtasksperchild=1) as pool:
        rows = pool.map(run_hour, jobs, chunksize=1)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "travel_times.json").write_text(json.dumps(rows, indent=1))
    (RESULTS / "travel_time_summary.json").write_text(json.dumps(summarize(rows), indent=1))


def summarize(rows):
    """Per network, demand and target: mean over seeds, difference to the local target, and for the agents with a second
    head the paired difference to the control with a value network of the same size."""
    def standard_error(values):
        return float(np.std(values, ddof=1) / np.sqrt(len(values)))

    summary = []
    for name, files in NETWORKS.items():
        for demand in files["demands"]:
            runs = {target: [row for row in rows if (row["network"], row["demand"], row["target"]) == (name, demand, target)] for target in TARGETS}
            times = {target: np.array([row["travel_time"] for row in runs[target]]) for target in TARGETS}
            local = times["local"]
            for target, values in times.items():
                entry = dict(network=name, demand=demand, target=target, travel_times=values.tolist(), mean=float(values.mean()), standard_deviation=float(values.std(ddof=1)),
                             final_training_loss=[row["final_training_loss"] for row in runs[target]])
                if target != "local":
                    difference = float(values.mean() - local.mean())
                    entry["difference_percent"] = 100 * difference / float(local.mean())
                    entry["difference_in_standard_errors"] = difference / float(np.hypot(standard_error(values), standard_error(local)))
                if target in ("coupled_head", "decoupled_head"):
                    paired = values - times["local_96"]
                    entry["paired_difference_to_local_96"] = dict(mean=float(paired.mean()), standard_error=standard_error(paired), seeds_below=int((paired < 0).sum()))
                summary.append(entry)
    return summary


def measure(name, seed):
    """Reach, variance, slope and lag profile of the local agent, in new rollouts with a share MEASURE_EPSILON of random phases.

    A deviation is a decision with a random phase other than the greedy one. TD errors use the agent's own values.
    """
    generator = torch.Generator().manual_seed(7)
    rollouts = Rollouts(name)
    neighbors = rollouts.network.neighbors
    agent = load_agent(name, "local", seed)
    local_targets, td_errors, rewards, deviations, value_gaps = [], [], [], [], []
    lag_sums = torch.zeros(LAGS, 2, 3, dtype=torch.float64)      # per lag, with and without a deviation: count, sum, sum of squares
    with torch.no_grad():
        for generation in range(MEASURE_GENERATIONS[name]):
            rollouts.start(MEASURE_ROLLOUTS, generator)
            view = rollouts.observe()
            first = len(td_errors)
            for decision in range(HORIZON):
                values = agent(rollouts.phase, view)
                greedy = values.argmax(-1)
                action = explore(greedy, MEASURE_EPSILON, generator)
                reward = rollouts.decide(action, decision)
                view = rollouts.observe()
                chosen = values.gather(-1, action[..., None])[..., 0]
                target = reward + GAMMA * agent(rollouts.phase, view).max(-1)[0]
                local_targets.append(target - values.max(-1)[0])
                td_errors.append(target - chosen)
                rewards.append(reward)
                deviations.append(action != greedy)
                value_gaps.append(chosen - values.max(-1)[0])
            if generation < LAG_GENERATIONS:
                for lag in range(LAGS):
                    for decision in range(HORIZON - lag):
                        later = td_errors[first + decision + lag] @ neighbors.T
                        for group, mask in enumerate((deviations[first + decision], ~deviations[first + decision])):
                            values_later = later[mask].double()
                            lag_sums[lag, group, 0] += len(values_later)
                            lag_sums[lag, group, 1] += values_later.sum()
                            lag_sums[lag, group, 2] += (values_later * values_later).sum()
    lag_decisions = LAG_GENERATIONS * HORIZON
    deviation = torch.stack(deviations)
    td_error = torch.stack(td_errors)
    local_target = torch.stack(local_targets)
    at_neighbors = td_error @ neighbors.T
    at_others = td_error.sum(-1, keepdim=True) - td_error - at_neighbors

    def change(quantity):
        with_deviation, without = quantity[deviation], quantity[~deviation]
        standard_error = (with_deviation.var() / len(with_deviation) + without.var() / len(without)).sqrt()
        return dict(change=float(with_deviation.mean() - without.mean()), standard_error=float(standard_error))

    result = dict(deviations=int(deviation.sum()), decisions=deviation.numel())
    result["change_with_a_deviation"] = dict(local_target=change(local_target), td_errors_of_neighbors=change(at_neighbors), td_errors_of_others=change(at_others))
    result["variance"] = dict(local_td_error=float(local_target[~deviation].var()), td_errors_of_neighbors=float(at_neighbors[~deviation].var()),
                              td_errors_of_others=float(at_others[~deviation].var()))

    # Over all decisions and with the mean of each intersection removed: the variance of the summed TD errors against the
    # sum of their variances, the variance of the local reward, and the mean correlation between the rewards of two intersections.
    n = td_error.shape[-1]
    centered = td_error.flatten(0, 1)
    centered = centered - centered.mean(0)
    result["variance"]["summed_td_errors"] = float(centered.sum(1).var())
    result["variance"]["ratio_of_summed_td_errors"] = float(centered.sum(1).var() / centered.var(0).sum())
    centered = torch.stack(rewards).flatten(0, 1)
    centered = centered - centered.mean(0)
    result["variance"]["local_reward"] = float(centered.var(0).mean())
    result["variance"]["mean_correlation_of_rewards"] = float((torch.corrcoef(centered.T).sum() - n) / (n * (n - 1)))

    # Slope of the neighbors' summed TD errors on the value difference between the phase taken and the greedy phase.
    mask = deviation[:lag_decisions]
    x = torch.stack(value_gaps)[:lag_decisions][mask]
    y = at_neighbors[:lag_decisions][mask]
    x_centered = x - x.mean()
    slope = (x_centered * y).sum() / (x_centered * x_centered).sum()
    residual = y - (y.mean() - slope * x.mean()) - slope * x
    result["slope"] = dict(slope=float(slope), standard_error=float((residual.var() / (x_centered * x_centered).sum()).sqrt()))

    # Change of the neighbors' summed TD errors 0 to LAGS - 1 decisions after a deviation.
    profile = []
    for lag in range(LAGS):
        count, total, squares = lag_sums[lag].T          # each: with a deviation, without
        mean = total / count
        variance_of_mean = (squares / count - mean ** 2) / count
        profile.append(dict(lag=lag, change=float(mean[0] - mean[1]), standard_error=float(variance_of_mean.sum().sqrt())))
    changes = [entry["change"] for entry in profile]
    result["lag_profile"] = dict(lags=profile, sum=sum(changes), discounted_sum=sum(GAMMA ** lag * changes[lag] for lag in range(LAGS)),
                                 share_returned=-(changes[2] + changes[3]) / (changes[0] + changes[1]))

    RESULTS.mkdir(exist_ok=True)
    file = RESULTS / "measurements.json"
    results = json.loads(file.read_text()) if file.exists() else {}
    results[f"{name}_seed{seed}"] = result
    if f"{name}_seed1" in results and f"{name}_seed2" in results:
        seed_1, seed_2 = results[f"{name}_seed1"], results[f"{name}_seed2"]
        results[f"{name}_mean_of_seeds_1_and_2"] = dict(
            change_with_a_deviation={key: (seed_1["change_with_a_deviation"][key]["change"] + seed_2["change_with_a_deviation"][key]["change"]) / 2 for key in seed_1["change_with_a_deviation"]},
            variance={key: (seed_1["variance"][key] + seed_2["variance"][key]) / 2 for key in seed_1["variance"]})
    file.write_text(json.dumps(results, indent=1))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("train", "evaluate", "measure"))
    parser.add_argument("--network", choices=tuple(NETWORKS))
    parser.add_argument("--target", choices=TARGETS, default="local")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=6)
    arguments = parser.parse_args()
    torch.set_num_threads(2)
    if arguments.command == "train":
        train(arguments.network, arguments.target, arguments.seed)
    elif arguments.command == "evaluate":
        evaluate(arguments.workers)
    else:
        print(json.dumps(measure(arguments.network, arguments.seed), indent=1))
