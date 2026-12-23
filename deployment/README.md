# Deploying DORAI in the FORTIS pilot

DORAI takes part in the pilot as an Open Call project with the abbreviation `DORAI`, following
the FORTIS integration template: ROS 2 Humble, one versioned image, host networking, one shared
`ROS_DOMAIN_ID`, endpoints registered in `shared_interfaces`.

| | |
|---|---|
| Image | `fortis/dorai:<version>`, CPU only (no `runtime: nvidia`) |
| Compose service | `dorai` |
| Start command | `ros2 launch dorai_bringup solution.launch.py` |
| Variables | `DORAI_*`, described in [.env.example](.env.example) |
| Mounts | the models, read-only, at `/srv/models`; `/dev/snd` for the microphones |
| Writes | nothing |
| Memory | 5.6 GB measured with Whisper and the intent model, 3.0 GB with Nemotron (arm64 development machine) |
| Start-up | about 30 s until the intent model is ready, same machine |

To join the pilot, copy the `dorai` service of [docker-compose.yml](docker-compose.yml), the
DORAI section of [.env.example](.env.example) and the entry in [deployment.yaml](deployment.yaml)
into the pilot's files of the same names. The files here also run DORAI on its own.

## Endpoints

Registered in [interfaces.yaml](../shared_interfaces/shared_interfaces/interfaces.yaml), all
reliable, volatile, depth 10:

| Endpoint | Type | Content |
|---|---|---|
| `/fortis/dorai/plan` | `std_msgs/String` | JSON robot plan of one spoken command |
| `/fortis/dorai/stop` | `std_msgs/String` | `stop` or `estop`, published at once |
| `/fortis/dorai/say` | `std_msgs/String` | a question or refusal to speak to the talker |
| `/fortis/dorai/transcript`, `partial_transcript` | `std_msgs/String` | recognised text |
| `/fortis/dorai/doa`, `doa_state` | `std_msgs/Float32`, `Float32MultiArray` | talker bearing; no message means no talker |
| `/fortis/dorai/clean_audio` | `std_msgs/Float32MultiArray` | enhanced speech, 16 kHz mono |
| `/fortis/dorai/stt_status`, `intent_status` | `std_msgs/String` | JSON status every 5 s |

Topics under `/fortis/dorai/debug/` are not part of the contract. DORAI subscribes to no topic of
another participant yet.

The nodes themselves use the short `/dorai_*` names; the launch file remaps them. At startup it
compares names, types and QoS with `interfaces.yaml` and stops if they differ
([contract.py](../ros2/dorai_bringup/dorai_bringup/contract.py)).

`shared_interfaces/` in this repository is the template's stand-in plus the DORAI entries. When
the FORTIS repository exists, replace the folder with it as a pinned Git submodule and submit the
DORAI entries there as a merge request.

## Build

From the repository root:

```bash
docker build -t fortis/dorai:0.1.0 .
```

Build it on, or for, the architecture of the pilot machine. Give every change a new version, and
set it in `.env.example` and `deployment.yaml`.

## Install and start

1. Download the models on the host (4.3 GB):

   ```bash
   MODELS="whisper nemotron intent" DEST=/srv/models/dorai bash ros2/stt_mod/scripts/download_models.sh
   ```

2. Create the settings and check them, in particular `ROS_DOMAIN_ID` and `DORAI_MIC_NAME_FILTER`:

   ```bash
   cd deployment
   cp .env.example .env
   docker compose config
   ```

3. Start, and read the log:

   ```bash
   docker compose up -d
   docker compose logs -f dorai
   ```

After a change in `.env`, recreate the container; `restart` keeps the old values:

```bash
docker compose up -d --no-deps --force-recreate dorai
```

## Check

```bash
docker compose exec dorai /ros_entrypoint.sh ros2 topic list
docker compose exec dorai /ros_entrypoint.sh ros2 topic echo --once /fortis/dorai/intent_status
```

Without a talker, the intent stage can be tried by publishing a transcript; the plan appears on
`/fortis/dorai/plan`:

```bash
docker compose exec dorai /ros_entrypoint.sh ros2 topic pub --once /fortis/dorai/transcript std_msgs/msg/String "{data: 'Artaban go to welding station two'}"
```

## Behaviour to know

* **A failure stops the container.** A missing model, no microphone, a bad `DORAI_*` value or a
  node that exits ends the container with a non-zero code, and Docker restarts it. DORAI does not
  silently fall back to Nemotron or to the rule parser here, as the nodes do on their own.
* **Direction of arrival is off by default.** `voice` and `doa` cannot open the same device. Add
  `doa` to `DORAI_NODES` when the robot has a separate array for it, and set `DORAI_DOA_DEVICE`.
* **Middleware.** All participants must use the same `RMW_IMPLEMENTATION`. With Fast DDS (empty
  value), containers that share the host network but not the IPC namespace can discover each other
  and still exchange no data; then every service needs `ipc: host`. Cyclone DDS does not need it.
