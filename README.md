# Hinger Game (with ASL input)
This project is split into two parts, with the first part handling the implementation of the Hinger game, and the second part handling the recognition of ASL signs from a right hand.

# Setup Instructions (Windows)
1. Install latest version of Python 3.12 from [https://www.python.org/downloads/release/python-31210/](https://www.python.org/downloads/release/python-31210/).

2. Enter the root of the project directory via Windows Powershell, and create a virtual environment by running the following command:
```
python -m venv .venv
```

3. Enter the virtual environment:
```
.venv\Scripts\Activate.ps1
```

4. Install the necessary packages:
```
pip install -r requirements.txt
```

5. To run the base Hinger game (without ASL input), run this command:
```
python a3_game.py
```

5. To run the advanced Hinger game (with ASL input), run this command:
```
python a3_advGame.py
```
