from jackdaw.bridge import LiveBackend


def main() -> None:
    from sb3_contrib import MaskablePPO
    from jackdaw.env import DirectAdapter
    from atermaj.atermaj_env import AtermajEnv
    from atermaj.aterlog import Aterlog
    from jackdaw.env import BalatroGymnasiumEnv

    MODEL_NAME = "ATERMaJ_LIVE"
    CHUNKS = 5
    ATERLOG = Aterlog()

    ALREADY_RESET_STEPS = False

    #  HEEEEY!!! DONT FORGET TO TEST THIS AGAINST THE LIVE GAME EVENTUALLY!!! 
    
    # LOCAL TRAINING
    env = AtermajEnv(adapter_factory=DirectAdapter, reward_shaping=True, back_keys=["b_blue"], max_steps=1_000_000)
    for _ in range(CHUNKS):
        env = AtermajEnv(adapter_factory=DirectAdapter, reward_shaping=True, back_keys=["b_blue"], max_steps=2_000_000)
        
        try:
            model = MaskablePPO.load(path=f"models/{MODEL_NAME}.zip", env=env, verbose=1, tensorboard_log=f"runs/{MODEL_NAME}", custom_objects={"learning_rate": 1e-4, "ent_coef": 0.01})
            model.learn(total_timesteps=200_000, reset_num_timesteps=(not ALREADY_RESET_STEPS), callback=ATERLOG)

            ALREADY_RESET_STEPS = True

            model.save(f"models/{MODEL_NAME}")
        finally:
            env.close()
            
    # LIVE DEMO
    # env = AtermajEnv(adapter_factory=DirectAdapter, reward_shaping=True, back_keys=["b_blue"], max_steps=2_000_000, live_backend=LiveBackend("127.0.0.1", 12346))
    # model = MaskablePPO.load(path=f"models/{MODEL_NAME}.zip", env=env)
    # obs, _ = env.reset()
    # while True:
    #     action, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
    #     obs, reward, terminated, truncated, info = env.step(action)
    #     if terminated or truncated:
    #         obs, _ = env.reset()