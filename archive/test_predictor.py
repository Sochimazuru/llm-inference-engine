from simulator.perf.predictor import ServingPredictor

p = ServingPredictor()

res = p.predict_request(
    prompt_tokens=512,
    output_tokens=128,
    queue_depth=20,
    batch_size=4,
    num_gpus=2
)

print(res)