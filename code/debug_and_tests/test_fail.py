with open('code/model_trainer.py', 'r') as f:
    content = f.read()
content = content.replace(
    "outputs = self.model(inputs, met_data)",
    """if inputs.dim() != 4:
                    print(f"Inputs shape: {inputs.shape}")
                    sys.exit(1)
                outputs = self.model(inputs, met_data)"""
)
content = "import sys\n" + content
with open('code/model_trainer.py', 'w') as f:
    f.write(content)
