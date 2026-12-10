If you're reading this from Canvas, I was asked not to provide the models in this submission, although I left the TensorBoard logs. If you'd like to have the models, please download them from the public repository: https://github.com/EthanScottWalden/atermaj

# General prereqs

Download Python 3.13 or higher and the uv package manager (`pip install uv`) if you don't have them already, and run `uv sync` with the project folder open to install project dependencies in a virtual environment. 

This program assumes models are stored in the models folder. Make sure that the model you want to load is correctly specified with MODEL_NAME in \_\_init\_\_.py. The program crashes if the model doesn't exist, so use a preexisting one from my repository or elsewhere, or edit \_\_init\_\_.py to add code that creates a new one if you'd like.

# Prereqs for making it play Balatro

Download Balatro, Lovely injector (https://github.com/ethangreen-dev/lovely-injector), Steamodded (https://docs.smods.dev/), and Balatrobot (https://coder.github.io/balatrobot/latest/installation/), *in that order*. Furthermore, if you're on Windows and didn't already have an older version of Lovely installed, add the path to the winmm.dll file you copied into the Balatro directory to your system environment variables under the name BALATROBOT_LOVELY_PATH. You may have to do similar things on other OSes, although I wouldn't know for sure.

Be aware that Balatrobot messes with your game settings whenever you open Balatro. If you don't want this to happen, you'll need to edit the mod's source code. I was able to fix it by commenting out most of configure_settings() in src/lua/settings.lua in the Balatrobot mod source code.

# How to run local training

To run a training session, uncomment the code under the LOCAL TRAINING comment and comment out the code under the LIVE DEMO comment in \_\_init\_\_.py. Run `uv run atermaj` with the project folder open.

# How to view TensorBoard logs

Run `uv run tensorboard --logdir runs` with the project folder open to view all TensorBoard runs; run `uv run tensorboard --logdir=runs/{MODEL NAME HERE}` with the project folder open to view runs for a specific model. You should already have TensorBoard installed from the `uv sync` earlier.

# How to run live against REAL Balatro

To make a model play the actual game, comment out the code under the LOCAL TRAINING comment and uncomment the code under the LIVE DEMO comment in \_\_init\_\_.py. Run `uvx balatrobot serve` in any terminal and then run `uv run atermaj` with the project folder open.

You're likely to run into errors where the model attempts to purchase an item it can't afford or tries to cash out before a round is complete. This is an issue with the version of the Jackdaw engine I'm using, not with my code, as the engine is not actually 1-to-1 with the actual game. A crash occurs when the Jackdaw gymnasium environment and real Balatro diverge, which I think is reasonable behavior for my subclass, especially since making it play actual Balatro is more so just cool than practical.