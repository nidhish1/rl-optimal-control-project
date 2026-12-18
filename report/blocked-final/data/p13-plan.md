# P13 matched search and model-free comparison
{
  "sha": {
    "run.py": "f6d6ba0ee99120f5ef6fce2fa6ab166a4111a2011b2c6ccfe52c8307b948fde8",
    "dev.py": "e259b45a2ee9992f8c998de84b73e5e68131a6f9defc1989bf5e350d755b1486",
    "metrics.py": "2ee229765b125174b9829f614bf3d41862eb1eedc7980f56603738993be3ebf5",
    "job.sbatch": "6efb181cba14ba0e6dd2c4c779ea4fc5cfaa6611426d1705d55260b006c90824",
    "analyse.py": "d5fd1b2ced7bef453f69627e8b3634e11e5d116ac2c18f6fb365736d5268642f",
    "register.py": "1d3cb8d198c079d3e4a9a650a97f9e38626cd6af611a170c66dfaac42e817f63",
    "dev/results.json": "ac1dec59e359bbc3d80422846f2800b30e590a819a6e03c7f13b85ce9ec69ea5",
    "head2.pt": "252ac1c7af3e4d5d72fd4c3c2f3b3fba9ce708d6038cbb7f16d0f5a531df59fa",
    "training.json": "ccc6fb000e3c50f8fed83b5006fe1fa4e9cf5f7a2ad0479d16c799bcebdc4332",
    "ppo.zip": "08d431f4a5c6bf6210dcdd8b668ce2c44c512e0d678c81308177c0fa295396ed",
    "vecnormalize.pkl": "c3eb43670a8786ee82b8393e17ba47d817708b68402b30a7b8580731124f8454",
    "retention.py": "48322a112108be0e80c1782f7f04cbfafb82434e16cbc50de0d8c157dfb714d6",
    "addendum.py": "bc5f88b0f206c841015767ef0e7d0909c2074dac6914ef1dfe8eca00e7feda29"
  },
  "protocol": "2001800 through 2002199, 400 fresh blocked maps. H5 refit 2 with 64 or 128 candidates (elite fraction 1/8) crossed with 2 or 4 iterations and deterministic mixed PPO 2. All checkpoints fixed by P6 and P11. Environment seed is layout ID. Controller seed 0 and planner generator reset per map. One episode per arm per map, no repeats, exclusions or replacements. Rotate order by layout ID modulo five in same process. Two primary paired success contrasts using exact two-sided McNemar at .025 each. Predict 64x4 beats 128x2 at equal 256 proposals, and PPO2 has at least as many successes as H5 128x4. Directional point predictions are distinct from significance and do not imply equivalence. Wilson 95% per arm. Exploratory paired marginal effects on success (average of two increases in width or rounds), interaction (width effect at four minus two rounds), collision, timeout and median paired ratio of episode mean act times. Bootstrap paired maps 10000 times seed 912, percentile 95%. Do not pool earlier samples.",
  "preflight_secondary": "Before confirmation: 128x2 had 20/20 vs 13/20 for 64x4 in development, contrary to the original directional prediction, which remains locked. Evaluate 128x2 as a secondary deployment option vs 128x4, using the same conservative P12 rule: one-sided 95% exact binomial upper limit on probability of full-only success below 0.05, and median paired latency ratio upper 95% bootstrap endpoint below 0.70. Separate decision screen, no new primary test."
}