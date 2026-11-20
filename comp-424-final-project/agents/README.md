Current student agent up for submission:
`student_agent.py`: Alpha-beta search with evaluation E3, searching the 10 best moves plus up to 4 forcing moves at deeper levels.

All other candidates are in `experiments/`.


## Commands to run games:

From the repo root.

One game with every move printed:
```bash
python simulator.py --player_1 {agent 1 path} --player_2 {agent 2 path}
```
e.g.
```bash
python simulator.py --player_1 experiments/players/ab_e1.py --player_2 experiments/players/ab_e3.py
```

Several games with stats printed at the end:
```bash
python simulator.py --player_1 student_agent --player_2 random_agent --autoplay --autoplay_runs 2
```

For screen display, add `--display` to the command:
```bash
python simulator.py --player_1 student_agent --player_2 random_agent --display
```

Yourself vs an agent:
```bash
python simulator.py --player_1 human_agent --player_2 student_agent --display
python simulator.py --player_1 student_agent --player_2 human_agent --display
```


## Commands to run linux environment (via docker): 

From the repo root. Build the image once:
```bash
docker build -t gg-linux docker
```
Then put `bash docker/gg.sh` to run a command in the container:
```bash
bash docker/gg.sh python validate_submission.py agents/student_agent.py
bash docker/gg.sh python simulator.py --player_1 random_agent --player_2 student_agent --autoplay --strict
```
...

Note: `--display` and `human_agent` do not work in the container.
