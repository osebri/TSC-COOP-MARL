"""Traffic environment: road networks, the CityFlow simulator (evaluation) and the learned traffic model (training)."""
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
HOUR = 3600
DECISION = 10            # seconds between two decisions
STEP = 5                 # seconds per step of the traffic model, and seconds without green after a phase change
STEPS = HOUR // STEP
PHASES = 4
LANES = 12               # entering lanes of an intersection: four approaches, each with a left, a through and a right lane
STOPPED_SPEED = 0.1      # m/s
NETWORKS = {             # the first demand is the one the agents are trained on
    "newyork": dict(roadnet="roadnet_16_3.json", demands=["anon_16_3_newyork_real.json"]),
    "jinan": dict(roadnet="roadnet_3_4.json", demands=["anon_3_4_jinan_real.json"]),
    "hangzhou": dict(roadnet="roadnet_4_4.json", demands=["anon_4_4_hangzhou_real.json", "anon_4_4_hangzhou_real_5734.json"]),
}


class Network:
    """A road network and one demand, as read from the CityFlow files. Lane l belongs to intersection l // 12."""

    def __init__(self, name, demand=None):
        self.folder = ROOT / "data" / "networks" / name
        self.roadnet_file = NETWORKS[name]["roadnet"]
        self.demand_file = demand or NETWORKS[name]["demands"][0]
        roadnet = json.loads((self.folder / self.roadnet_file).read_text())
        trips = [trip for trip in json.loads((self.folder / self.demand_file).read_text()) if trip["startTime"] < HOUR]
        roads = {road["id"]: road for road in roadnet["roads"]}
        width = {item["id"]: item["width"] for item in roadnet["intersections"]}
        signalized = [item for item in roadnet["intersections"] if not item["virtual"]]
        self.ids = [item["id"] for item in signalized]
        self.n = n = len(self.ids)
        self.lane_count = lane_count = n * LANES
        self.trips = len(trips)
        index = {identifier: k for k, identifier in enumerate(self.ids)}

        # Entering roads of every intersection: from the west, east, north and south.
        entering = []
        for identifier in self.ids:
            column, row = (int(part) for part in identifier.split("_")[1:])
            entering.append([f"road_{column - 1}_{row}_0", f"road_{column + 1}_{row}_2", f"road_{column}_{row + 1}_3", f"road_{column}_{row - 1}_1"])
        self.lane_ids = [f"{road}_{k}" for approaches in entering for road in approaches for k in range(3)]

        # Movements through every intersection and the lanes that each phase serves.
        movement = {}
        exit_road = {}
        phase_lanes = np.zeros((PHASES, LANES), bool)
        for item in signalized:
            j = index[item["id"]]
            for link_index, link in enumerate(item["roadLinks"]):
                lane = 3 * entering[j].index(link["startRoad"]) + link["laneLinks"][0]["startLaneIndex"]
                movement[link["startRoad"], link["endRoad"]] = (j, lane)
                exit_road[j, lane] = link["endRoad"]
                for phase in range(PHASES):
                    if lane % 3 != 2 and link_index in item["trafficLight"]["lightphases"][phase + 1]["availableRoadLinks"]:
                        phase_lanes[phase, lane] = True

        # Lanes are cut into cells of 5 s of free-flow travel, counted from the stop line. The last cell takes the rest.
        def length(road):
            points = road["points"]
            line = sum(math.dist((start["x"], start["y"]), (end["x"], end["y"])) for start, end in zip(points, points[1:]))
            return line - width[road["startIntersection"]] - width[road["endIntersection"]]

        road_length = np.array([[length(roads[road]) for road in approaches] for approaches in entering]).astype(np.float32)
        speed = np.array([[roads[road]["lanes"][1]["maxSpeed"] for road in approaches] for approaches in entering], np.float32)
        cell_length = speed * STEP
        cell_count = np.maximum(1, np.floor(road_length / cell_length)).astype(int)
        last_cell = (road_length - (cell_count - 1) * cell_length) / cell_length
        self.cell_count = np.repeat(cell_count, 3, 1).reshape(-1)
        self.cell_length = np.repeat(cell_length, 3, 1).astype(np.float32).reshape(-1)
        self.lane_length = np.repeat(road_length, 3, 1).astype(np.float32).reshape(-1)
        self.max_cells = max_cells = int(self.cell_count.max())
        lanes = torch.arange(lane_count)
        self.last_index = torch.as_tensor(self.cell_count - 1)
        self.last_cell = torch.as_tensor(np.repeat(last_cell, 3, 1).astype(np.float32).reshape(-1)).float()
        self.cell_size = (torch.arange(max_cells)[None] < torch.as_tensor(self.cell_count)[:, None]).float()
        self.cell_size[lanes, self.last_index] = self.last_cell

        # Signals.
        self.phase_lanes = torch.as_tensor(phase_lanes)
        self.right_turn = torch.arange(LANES) % 3 == 2
        self.turn = F.one_hot(lanes % 3, 3).float()

        # Links between intersections: the lanes a lane delivers into, and the lanes that feed its link.
        downstream = -np.ones((lane_count, 3), int)
        upstream = -np.ones((lane_count, 3), int)
        from_inside = np.zeros(lane_count, np.float32)
        for j in range(n):
            for lane in range(LANES):
                road = exit_road[j, lane]
                target = index.get(roads[road]["endIntersection"], -1)
                if target >= 0:
                    approach = entering[target].index(road)
                    downstream[j * LANES + lane] = [target * LANES + 3 * approach + k for k in range(3)]
            for approach in range(4):
                source = index.get(roads[entering[j][approach]]["startIntersection"], -1)
                if source < 0:
                    continue
                first = j * LANES + 3 * approach
                from_inside[first:first + 3] = 1
                for lane in range(LANES):
                    if exit_road[source, lane] == entering[j][approach]:
                        upstream[first:first + 3, lane % 3] = source * LANES + lane
        self.has_downstream = torch.as_tensor((downstream >= 0).all(1)).float()
        self.downstream = torch.as_tensor(np.where(downstream >= 0, downstream, 0))
        self.has_upstream = torch.as_tensor(upstream >= 0).float()
        self.upstream = torch.as_tensor(np.where(upstream >= 0, upstream, 0))
        self.from_inside = torch.as_tensor(from_inside)
        self.neighbors = torch.zeros(n, n)
        for lane in range(lane_count):
            if self.has_downstream[lane]:
                here, there = lane // LANES, int(self.downstream[lane, 0]) // LANES
                self.neighbors[here, there] = self.neighbors[there, here] = 1

        # Demand: vehicles scheduled to enter every lane in every step, and the turning shares of every lane.
        scheduled = np.zeros((STEPS, lane_count), np.float32)
        turns = np.zeros((lane_count, 3))
        for trip in trips:
            path = [movement[pair] for pair in zip(trip["route"], trip["route"][1:])]
            scheduled[trip["startTime"] // STEP, path[0][0] * LANES + path[0][1]] += 1
            for (j, lane), (_, next_lane) in zip(path, path[1:]):
                turns[j * LANES + lane, next_lane % 3] += 1
        total = turns.sum(1, keepdims=True)
        self.scheduled = torch.as_tensor(scheduled)
        self.turn_share = torch.as_tensor(np.where(total > 0, turns / np.maximum(total, 1), 1 / 3)).float()

        # Marks the two cell boundaries next to the stop line.
        self.near_stop_line = torch.zeros(2, max_cells - 1)
        self.near_stop_line[0, 0] = 1
        self.near_stop_line[1, 1] = 1


class Simulator:
    """One hour of CityFlow. A phase is chosen for every intersection every 10 s; a change costs 5 s without green."""

    def __init__(self, network):
        import cityflow
        self.network = network
        config = dict(interval=1, seed=0, laneChange=False, dir=str(network.folder) + "/", roadnetFile=network.roadnet_file,
                      flowFile=network.demand_file, rlTrafficLight=True, saveReplay=False)
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as file:
            json.dump(config, file)
        self.engine = cityflow.Engine(file.name, thread_num=1)
        Path(file.name).unlink()
        n = network.n
        self.phase = np.ones(n, int)             # CityFlow phases 1 to 4; -1 while no approach has green
        self.pending = np.ones(n, int)
        self.changing = np.zeros(n, bool)
        self.duration = np.zeros(n, int)
        self.present = [set() for _ in range(n)]
        self.times = [dict() for _ in range(n)]
        for identifier in network.ids:
            self.engine.set_tl_phase(identifier, 1)
        self.track()

    def decide(self, action):
        """Applies one phase per intersection (0 to 3) for 10 s."""
        ids = self.network.ids
        for _ in range(DECISION):
            previous = self.phase.copy()
            was_changing = self.changing.copy()
            for k in np.flatnonzero(was_changing & (self.duration >= STEP)):
                self.phase[k] = self.pending[k]
                self.engine.set_tl_phase(ids[k], int(self.phase[k]))
                self.changing[k] = False
            free = ~was_changing
            self.pending[free] = np.asarray(action)[free] + 1
            for k in np.flatnonzero(free & (self.phase != self.pending)):
                self.engine.set_tl_phase(ids[k], 0)
                self.phase[k] = -1
                self.changing[k] = True
            self.engine.next_step()
            self.duration = np.where(self.phase == previous, self.duration + 1, 1)
            self.track()

    def track(self):
        """Records when every vehicle is on the entering lanes of every intersection."""
        now = self.engine.get_current_time()
        on_lane = self.engine.get_lane_vehicles()
        for k in range(self.network.n):
            present = set()
            for lane in self.network.lane_ids[k * LANES:(k + 1) * LANES]:
                present.update(on_lane[lane])
            for vehicle in present - self.present[k]:
                self.times[k].setdefault(vehicle, [now, None])
            for vehicle in self.present[k] - present:
                self.times[k][vehicle][1] = now
            self.present[k] = present

    def cells(self):
        """Vehicles and stopped vehicles in every cell of every lane."""
        network = self.network
        on_lane = self.engine.get_lane_vehicles()
        distance = self.engine.get_vehicle_distance()
        speed = self.engine.get_vehicle_speed()
        vehicles = np.zeros((network.lane_count, network.max_cells), np.int32)
        stopped = np.zeros((network.lane_count, network.max_cells), np.int32)
        for lane, identifier in enumerate(network.lane_ids):
            for vehicle in on_lane[identifier]:
                to_stop_line = network.lane_length[lane] - distance[vehicle]
                cell = max(min(int(to_stop_line // network.cell_length[lane]), network.cell_count[lane] - 1), 0)
                vehicles[lane, cell] += 1
                stopped[lane, cell] += speed[vehicle] < STOPPED_SPEED
        return vehicles, stopped

    def travel_time(self):
        """Approach travel time: per vehicle, the time spent on lanes that enter an intersection. Also the number of vehicles."""
        total = {}
        for times in self.times:
            for vehicle, (entered, left) in times.items():
                total[vehicle] = total.get(vehicle, 0.0) + ((HOUR if left is None else left) - entered)
        return float(np.mean(list(total.values()))), len(total)


def mlp(inputs, outputs, hidden):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, outputs))


def shares(function, features, occupied):
    """sigmoid(function(features)) where a cell holds vehicles, 0 elsewhere."""
    result = torch.zeros(occupied.shape)
    if occupied.any():
        result = result.masked_scatter(occupied, torch.sigmoid(function(features[occupied])[:, 0]))
    return result


def draw(count, share, generator):
    return torch.binomial(count, share.clamp(0, 1), generator=generator)


class TrafficModel(nn.Module):
    """Learned model of traffic on the cells of a network. Five functions shared by all cells give the flows of a 5 s step.

    A state holds, for N copies of a network: vehicles and stopped vehicles per cell [N, lanes, cells], the vehicles inside
    the intersection by the lane they came from [N, lanes], and the vehicles waiting outside the network [N, lanes].
    """

    def __init__(self):
        super().__init__()
        self.cross_stop_line = mlp(12, 1, 64)    # share of the first cell that crosses the stop line
        self.leave_junction = mlp(10, 1, 64)     # share of the vehicles inside the intersection that reach the next link
        self.advance = mlp(13, 1, 64)            # share of a cell that moves into the next cell
        self.entry_room = mlp(3, 1, 64)          # vehicles that can enter a lane from outside the network
        self.stand_still = mlp(12, 1, 64)        # share of a cell's vehicles that are stopped after the step

    def step(self, network, state, scheduled, green, green_before, generator):
        """One 5 s step. Vehicles move in whole numbers, by binomial draws from the predicted shares."""
        vehicles, stopped, in_junction, outside = state["vehicles"], state["stopped"], state["in_junction"], state["outside"]
        copies = vehicles.shape[0]
        lane_count, cells = network.lane_count, network.max_cells
        zero = torch.zeros(copies, lane_count, 1)
        density = vehicles / 5
        stopped_density = stopped / 5
        cell_size = network.cell_size.expand(copies, lane_count, cells)
        last = network.last_index.expand(copies, lane_count)[..., None]
        last_density = vehicles.gather(2, last)[..., 0] / network.last_cell / 5
        last_stopped = stopped.gather(2, last)[..., 0] / network.last_cell / 5
        ahead = (last_density[:, network.downstream] * network.turn_share).sum(-1) * network.has_downstream
        ahead_stopped = (last_stopped[:, network.downstream] * network.turn_share).sum(-1) * network.has_downstream
        leaves_network = (1 - network.has_downstream).expand(copies, lane_count)
        lane = [network.turn.expand(copies, lane_count, 3), green[..., None], green_before[..., None], ahead[..., None],
                ahead_stopped[..., None], leaves_network[..., None]]

        # Out of the first cell, over the stop line.
        features = torch.cat([density[:, :, :1], stopped_density[:, :, :1], cell_size[:, :, :1], (in_junction / 5)[..., None]] + lane, -1)
        crossed = draw(vehicles[:, :, 0], shares(self.cross_stop_line, features, vehicles[:, :, 0] > 0), generator)

        # Out of the intersection, onto the next link.
        inside = in_junction + crossed
        features = torch.cat([(in_junction / 5)[..., None], (crossed / 5)[..., None]] + lane, -1)
        released = draw(inside, shares(self.leave_junction, features, inside > 0), generator)

        # From every other cell into the next cell towards the stop line.
        first, second = network.near_stop_line
        shape = (copies, lane_count, cells - 1)
        features = torch.stack([
            density[:, :, 1:], stopped_density[:, :, 1:], cell_size[:, :, 1:], density[:, :, :-1], stopped_density[:, :, :-1],
            torch.cat([zero, density[:, :, :-2]], 2), torch.cat([zero, stopped_density[:, :, :-2]], 2),
            first.expand(shape), second.expand(shape), (green[..., None] * first).expand(shape),
            (green_before[..., None] * first).expand(shape), (green[..., None] * second).expand(shape),
            (green_before[..., None] * second).expand(shape)], -1)
        advanced = draw(vehicles[:, :, 1:], shares(self.advance, features, vehicles[:, :, 1:] > 0), generator)

        # Into the network from outside.
        demand = outside + scheduled
        entered = torch.zeros(copies, lane_count)
        open_lane = (network.from_inside.expand(copies, lane_count) == 0) & (demand > 0)
        if open_lane.any():
            features = torch.stack([last_density, last_stopped, network.last_cell.expand(copies, lane_count)], -1)
            room = F.softplus(self.entry_room(features[open_lane])[:, 0])
            room = room.floor() + torch.bernoulli(room - room.floor(), generator=generator)
            entered = entered.masked_scatter(open_lane, torch.minimum(demand[open_lane], room))

        # Vehicles released from an intersection take the left, through or right lane of the next link by their turning shares.
        share = network.turn_share.expand(copies, lane_count, 3)
        left = draw(released, share[..., 0], generator)
        through = draw(released - left, share[..., 1] / (1 - share[..., 0]).clamp(min=1e-6), generator)
        by_turn = torch.stack([left, through, released - left - through], -1)
        own_turn = (torch.arange(lane_count) % 3).expand(copies, lane_count)[..., None, None].expand(copies, lane_count, 3, 1)
        from_upstream = (by_turn[:, network.upstream].gather(3, own_turn)[..., 0] * network.has_upstream).sum(-1)
        arrived = from_upstream * network.from_inside + entered

        outflow = torch.cat([crossed[..., None], advanced], -1)
        inflow = torch.cat([advanced, zero], -1).scatter_add(2, last, arrived[..., None])
        vehicles_after = (vehicles + inflow - outflow).clamp(min=0)

        # Vehicles that are stopped after the step.
        is_first = torch.zeros(cells)
        is_first[0] = 1
        features = torch.stack([
            vehicles_after / 5, density, stopped_density, cell_size, outflow / 5, inflow / 5, is_first.expand(copies, lane_count, cells),
            green[..., None] * is_first, green_before[..., None] * is_first, torch.cat([zero, density[:, :, :-1]], 2),
            torch.cat([zero, stopped_density[:, :, :-1]], 2), torch.cat([zero, vehicles_after[:, :, :-1] / 5], 2)], -1)
        stopped_after = draw(vehicles_after, shares(self.stand_still, features, vehicles_after > 0), generator)
        return dict(vehicles=vehicles_after, stopped=stopped_after, in_junction=(in_junction + crossed - released).clamp(min=0),
                    outside=(demand - entered).clamp(min=0))

    def decision(self, network, state, phase, action, step_index, generator):
        """One decision of 10 s (two steps) from step step_index [N]. Returns the new state and the rewards [N, intersections].

        The reward of an intersection is -0.25 x the stopped vehicles on its entering lanes, averaged over the 10 s.
        """
        copies = phase.shape[0]
        serves = network.phase_lanes | network.right_turn
        before = serves[phase]
        changing = torch.where((action == phase)[..., None], before, network.right_turn.expand_as(before))
        green = [lanes.reshape(copies, network.lane_count).float() for lanes in (before, changing, serves[action])]
        stopped_seconds = torch.zeros(copies, network.lane_count)
        for half in range(2):
            scheduled = network.scheduled[(step_index + half).clamp(max=STEPS - 1)]
            after = self.step(network, state, scheduled, green[half + 1], green[half], generator)
            stopped_seconds += 3 * state["stopped"].sum(-1) + 2 * after["stopped"].sum(-1)
            state = after
        reward = -0.25 * stopped_seconds.reshape(copies, network.n, LANES) / DECISION
        return state, reward.sum(-1)


def load_traffic_model():
    model = TrafficModel()
    model.load_state_dict(torch.load(ROOT / "weights" / "traffic_model.pt"))
    return model.eval()
