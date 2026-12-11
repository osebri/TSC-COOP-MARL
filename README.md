# Code for "An Analysis of Team Learning Targets in Multi-Agent Reinforcement Learning for Traffic Signal Control"

This folder holds the code, the inputs and the trained agents behind the results of the paper.

| Path | Content |
|---|---|
| `traffic.py` | Road networks, the CityFlow simulator and the learned traffic model |
| `agents.py` | The learning targets, training, evaluation and the measurements |
| `data/networks/` | Road networks and demands of New York, Jinan and Hangzhou, as released with CoLight |
| `data/logs/` | Simulator logs the training rollouts start from, 18 hours per network |
| `weights/traffic_model.pt` | The learned traffic model |
| `weights/<network>/` | The trained agents of the paper |
| `results/` | Output of `evaluate` and `measure` |

## Requirements

Linux, Python 3.10, PyTorch 2.6, NumPy 1.26 and CityFlow. Everything runs on a CPU.

CityFlow is built from its source. The results of the paper use the version given below.
CityFlow only runs on linux

```
sudo apt update && sudo apt install -y build-essential cmake curl
curl -L https://github.com/cityflow-project/CityFlow/archive/81ee0f47659ca66177a71f81676691c58ee89184.tar.gz | tar xz
cd CityFlow-81ee0f47659ca66177a71f81676691c58ee89184
mkdir -p extern/pybind11 extern/rapidjson
curl -L https://github.com/cityflow-project/pybind11/archive/a8ee79d08e9705e2903d5c20327d343ad1b70870.tar.gz | tar xz --strip-components=1 -C extern/pybind11
curl -L https://github.com/cityflow-project/rapidjson/archive/7b3d971b261ab624f745e9450b1620157e39cce5.tar.gz | tar xz --strip-components=1 -C extern/rapidjson
pip install .
python -c "import cityflow"
```

The second and third downloads are the two libraries that the CityFlow build needs.

With CMake 4 or newer, replace the install line by `CMAKE_POLICY_VERSION_MINIMUM=3.5 pip install .`.

## Commands

```
python agents.py evaluate --workers 6
python agents.py measure --network newyork --seed 1
python agents.py train --network newyork --target local --seed 7
```

`evaluate` runs every stored agent for one hour in CityFlow, a few minutes with six workers. It writes one row per run to `results/travel_times.json` and the statistics to `results/travel_time_summary.json`.

`measure` takes the local agent of one seed and writes its entry to `results/measurements.json`. One run takes one to three minutes.

`train` trains one agent in rollouts of the traffic model and stores it in `weights/<network>/`. It stops if that agent is already stored. One run of 20,000 updates takes about six minutes.

## Targets

| Name in the code | Name in the paper | Seeds |
|---|---|---|
| `local` | Local | 6 on New York, 3 on Jinan and Hangzhou |
| `local_96` | Local, 96 units | same |
| `coupled_head` | Coupled head | same |
| `decoupled_head` | Decoupled head | same |
| `neighborhood_value_sum` | Neighborhood value sum | same |
| `network_value_sum` | Network value sum | same |
| `neighborhood_reward` | Neighborhood reward | same |

An agent with a second head is stored as one network of 128 hidden units whose output is the sum of both heads.

## Results

| Result in the paper | File | Entry |
|---|---|---|
| Table III, travel times per run | `travel_times.json`, `travel_time_summary.json` | `travel_times`, `mean`, `difference_percent`, `difference_in_standard_errors` |
| Second head against its control | `travel_time_summary.json` | `paired_difference_to_local_96` |
| Hangzhou with 6,538 vehicles | `travel_time_summary.json` | demand `anon_4_4_hangzhou_real_5734.json` |
| Training losses | `travel_time_summary.json` | `final_training_loss`, the mean over updates 16,000 to 20,000 |
| Table IV | `measurements.json` | `<network>_mean_of_seeds_1_and_2` |
| Slope | `measurements.json` | `slope` of seed 1 |
| Lag profile and its sums | `measurements.json` | `lag_profile` of seeds 1 to 3 on New York, seed 1 on Jinan and Hangzhou |

## Notes

The stored agents give the travel times and the measurements of the paper exactly.

A new run of `train` does not return the stored weights, because the runs of the paper drew the initial weights in a different order. The updates are the same: from equal initial weights, `train` and the code of the paper's runs give equal weights.

The `local_96` agents of New York with seeds 4 to 6 are the value part of the `decoupled_head` agents of the same seeds. For the nine seeds that were trained in both ways, the two are identical.

The code that fits the traffic model is not part of this folder. The error of the model given in the setup section of the paper is therefore not computed here.
