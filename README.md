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

4. FOR WINDOWS USERS ONLY
```
This is not a requirement but to get the full experience with sound effects you will need to uncomment any code underneath comments marked as "#### LEAVE COMMENTED IF NOT ON WINDOWS", if you are a non Windows user disregard this and leave the commented sections of code untouched.
```

5. Install the necessary packages:
```
pip install -r requirements.txt
```

6. To run the base Hinger game (without ASL input), run this command:
```
python a3_game.py
```

7. To run the advanced Hinger game (with ASL input), run this command:
```
python a3_advGame.py
```

8. If running advanced Hinger game (with ASL input) via the command No. 7 above, there are pre-made input images for testing the gameplay in the following directory:
```
/Hands/advGame_ASL_Input
```
Similarly, go to "/Hands/advGame_ASL_Input/Incorrect Mappings.txt" to see which images in this set to avoid if you want only correct mappings, as we have pre-tested and found the image names written in this text file to map to incorrect letters, which is normal and expected to happen in any prediction algorithm to some extent.

9. To view plots as requested in the brief in more detail, visit the plots folder in the root directory, excluding the "/kNN/Historic Data (Experimentation)" folder as this was solely for testing the difference in kNN performance between using only the original 63 features, against using additional features such as joint angles or without joint angles.
