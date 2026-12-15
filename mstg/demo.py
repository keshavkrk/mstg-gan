import os

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
from .data import ANGLES
from .inference import Predictor, crop
from .loading import KINDS


def build(checkpoint, baseline, device):
    import gradio as gr

    proposed = Predictor(checkpoint, device)
    reference = Predictor(baseline, device) if baseline else None

    def prepare(im, ready, manual):
        if im is None:
            raise gr.Error("Choose an authorized image")
        try:
            box = tuple(map(int, manual.split())) if manual.strip() else None
            return crop(im, proposed.cfg["size"], box, ready)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc

    def run(im, angle):
        if im is None:
            raise gr.Error("Review the crop first")
        _, gallery, result, d = proposed.predict(im, int(angle), prepared=True)
        base = reference.predict(im, int(angle), prepared=True)[2] if reference else None
        return base, result, gallery, dict(zip(KINDS, d)) if d else {}

    with gr.Blocks(title="Tilted face frontalization", analytics_enabled=False) as app:
        gr.Markdown(
            "# Tilted face frontalization\nUse authorized downward views only. Check the crop. Yaw and upward pitch are unsupported. Generated details are estimates."
        )
        if proposed.cfg["smoke"]:
            gr.Markdown("**Smoke checkpoint · pipeline testing only**")
        with gr.Row():
            im = gr.Image(type="pil", label="Input", sources=["upload"])
            preview = gr.Image(type="pil", label="Review crop", interactive=False)
        prepared = gr.Checkbox(label="Already cropped square")
        manual = gr.Textbox(label="Optional manual box in pixels (left top side)")
        gr.Button("Preview crop").click(prepare, [im, prepared, manual], preview)
        angle = gr.Radio(list(ANGLES), value=75, label="Downward pitch in degrees")
        go = gr.Button("Generate", variant="primary")
        with gr.Row():
            base = gr.Image(label="Baseline", visible=bool(reference))
            result = gr.Image(label="Output", show_download_button=True)
        gallery = gr.Gallery(label="Intermediate stages", columns=5)
        scores = gr.JSON(label="Estimated synthetic degradation")
        go.click(run, [preview, angle], [base, result, gallery, scores])
    return app
