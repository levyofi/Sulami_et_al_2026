with open('code/model_trainer.py', 'r') as f:
    content = f.read()

content = content.replace(
    "inputs, met_data, labels = (chunk.to(self.device) for chunk in data)",
    """try:
                    inputs, met_data, labels = tuple(chunk.to(self.device) if hasattr(chunk, 'to') else torch.tensor(chunk, dtype=torch.float32).to(self.device) for chunk in data)
                except Exception as e:
                    print([type(c) for c in data])
                    raise e"""
)

with open('code/model_trainer.py', 'w') as f:
    f.write(content)
