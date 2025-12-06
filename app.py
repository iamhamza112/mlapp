import gradio as gr
import numpy as np
import mlflow.sklearn
import os

# ------------------------------
# Load model
# ------------------------------
# Make sure the "model" folder is in your repo or downloaded in this path
model = mlflow.sklearn.load_model("model")

FEATURE_NAMES = [
    'status_encoded',
    'stage_encoded',
    'environment_encoded',
    'hour',
    'month',
    'success_rate',
    'task_count',
    'task_type_encoded',
    'branch_type_encoded',
    'job_type_encoded',
    'day_of_week_encoded'
]

def predict(*vals):
    input_data = np.array([list(vals)])
    prediction = model.predict(input_data)[0]
    return f"{prediction}"  # Short output

# ------------------------------
# Stylish compact UI
# ------------------------------
css = """
<style>
.gradio-container {
    background: #f7f7f7;
    font-family: Arial, sans-serif;
}
h1 {
    text-align: center;
    font-size: 26px !important;
    margin-bottom: 15px;
}
#app-container {
    max-width: 900px;
    margin: auto;
}
.label {
    font-weight: bold !important;
}
#prediction-box textarea {
    width: 120px !important; /* smaller width */
    height: 30px !important; /* smaller height */
    font-size: 16px !important;
}
</style>
"""

with gr.Blocks() as demo:
    # Inject CSS
    gr.HTML(css)

    # Title
    gr.HTML("<h1>ML Prediction App</h1>")
    gr.HTML("<div style='text-align:center; margin-bottom:15px;'>Enter numeric values below:</div>")

    # Main container with row
    with gr.Row(elem_id="app-container"):
        # Inputs: split into two columns
        with gr.Column(scale=1):
            inputs = []
            for name in FEATURE_NAMES[:6]:
                inputs.append(gr.Number(label=name))
        with gr.Column(scale=1):
            for name in FEATURE_NAMES[6:]:
                inputs.append(gr.Number(label=name))

        # Output and button on the right
        with gr.Column(scale=1):
            output = gr.Textbox(label="Prediction", interactive=False, elem_id="prediction-box")
            predict_button = gr.Button("Predict", variant="primary")

    # Connect the button to prediction function
    predict_button.click(fn=predict, inputs=inputs, outputs=output)

# ------------------------------
# Launch for Railway
# ------------------------------
if __name__ == "__main__":
    # Read the port Railway provides
    port = int(os.environ.get("PORT", 8080))  # fallback for local testing
    demo.launch(server_name="0.0.0.0", server_port=port)
