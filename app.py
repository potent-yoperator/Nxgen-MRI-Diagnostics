# -*- coding: utf-8 -*-
"""Nxgen MRI: existing Gradio interface, integrated P2/P3 components.
Run from the repository root after installing requirements.txt.
"""
import os
import io
import base64
import subprocess
import warnings
from pathlib import Path

import gradio as gr
from PIL import Image
from pipeline.examples import RandomExamples
from pipeline.image_transforms import transform_image, vit_preview, segmentation_preview
from pipeline.report_generator import make_report, save_report, make_overlay

BASE_DIR = Path(__file__).resolve().parent


def initialize_pipeline():
    # Same shared checkpoint folders as the original app.
    import gdown
    output_dir = BASE_DIR / 'Nxgen-MRI-Checkpoints'
    output_dir.mkdir(parents=True, exist_ok=True)
    explicit = os.environ.get('NXGEN_SVM_PATH')
    rotation_probability_path = output_dir / 'dino_svm_rotation_20_probability.pkl'
    probability_path = output_dir / 'dino_svm_probability.pkl'
    baseline_path = output_dir / 'dino_svm_final.pkl'
    rotation_path = output_dir / 'dino_svm_rotation_20.pkl'
    features_path = output_dir / 'dino_training_features.npz'
    rotation_notebook_path = BASE_DIR / 'P2_rotation_results' / 'full' / rotation_path.name

    def find_file(path):
        if path.is_file():
            return path
        matches = sorted(output_dir.rglob(path.name))
        if len(matches) > 1:
            raise RuntimeError(f'Multiple checkpoint files named {path.name}; set NXGEN_SVM_PATH explicitly.')
        return matches[0] if matches else path

    if explicit:
        svm_path = Path(explicit).expanduser().resolve()
    else:
        if not any(find_file(p).is_file() for p in (rotation_probability_path, probability_path, baseline_path, rotation_path, features_path)) and not rotation_notebook_path.is_file():
            gdown.download_folder('https://drive.google.com/drive/folders/1vxG12WEvN5XWMv2DicLiKHmJWvKo-ZTi?usp=sharing',
                                  output=str(output_dir), quiet=False)
        # Prefer the actual P3 probability model. If its original training features
        # are available, reproduce it once, not on every request. P2 is selectable
        # via NXGEN_SVM_PATH; never combine two classifiers' predictions.
        rotation_probability_path = find_file(rotation_probability_path)
        probability_path = find_file(probability_path)
        features_path = find_file(features_path)
        if not rotation_probability_path.is_file() and not probability_path.is_file() and features_path.is_file():
            from pipeline.uncertainty import train_probability_svm
            try:
                train_probability_svm(features_path, probability_path)
            except Exception as exc:
                if not any(p.is_file() for p in (find_file(rotation_path), rotation_notebook_path, find_file(baseline_path))):
                    raise
                warnings.warn(f'P3 probability checkpoint could not be trained; using a saved SVM: {exc}')
        options = (rotation_probability_path, probability_path, find_file(rotation_path), rotation_notebook_path, find_file(baseline_path))
        svm_path = next((p for p in options if p.is_file()), baseline_path)

    source_dir = BASE_DIR / 'Brain-Tumor-Segmentation-BRISC-2025'
    checkpoint_dir = BASE_DIR / 'BRISC_SA-TransUNet_best_model'
    checkpoint_path = checkpoint_dir / 'best_model.pth'
    if not (source_dir / 'model' / 'UNet.py').is_file():
        if source_dir.exists():
            raise FileNotFoundError(f'Incomplete segmentation source directory: {source_dir}')
        subprocess.run(['git', 'clone', 'https://github.com/mohassan5286/Brain-Tumor-Segmentation-BRISC-2025.git',
                        str(source_dir)], check=True)
    if not checkpoint_path.is_file():
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        gdown.download_folder('https://drive.google.com/drive/folders/1eUHbgVAuqDQPBty_Rz8PPsF9EIr_IwAe',
                              output=str(checkpoint_dir), quiet=False)
        if not checkpoint_path.is_file():
            matches = sorted(checkpoint_dir.rglob('best_model.pth'))
            if len(matches) == 1:
                checkpoint_path = matches[0]
    for path in (svm_path, checkpoint_path, source_dir / 'model' / 'UNet.py'):
        if not path.is_file():
            raise FileNotFoundError(f'Required model file not found: {path}')

    from pipeline.dino import DINOFeatureExtractor
    from pipeline.dino_svm import DINOSVMClassifier
    from pipeline.segmentation import SATransUNet
    from pipeline.pipeline import MRIPipeline
    extractor = DINOFeatureExtractor()
    classifier = DINOSVMClassifier(svm_path=svm_path, extractor=extractor)
    segmenter = SATransUNet(checkpoint_path=checkpoint_path, source_dir=source_dir)
    pipeline = MRIPipeline(classifier=classifier, segmenter=segmenter)
    pipeline.checkpoint_name = svm_path.name
    return pipeline


# ==========================================
# SOURCE ATTRIBUTION
# Gradio interface adapted from:
# https://huggingface.co/spaces/ai-galileo/brain-tumor-segmentation/blob/main/app.py
# Original project license: MIT
# Modified to integrate BRISC classification, segmentation, and LLM-assisted analysis.
# ==========================================


def format_geometry(geometry):
    if geometry is None:
        return 'Segmentation not performed.'
    import math
    names = {'tumor_area': 'Predicted tumor area (pixels)', 'head_area': 'Head area (pixels)',
             'tumor_to_head_ratio': 'Tumor-to-head area ratio', 'tumor_blob_count': 'Connected mask components',
             'tumor_center_x': 'Center x (fraction of image width)', 'tumor_center_y': 'Center y (fraction of image height)'}
    lines = []
    for key, value in geometry.items():
        value = float(value)
        shown = 'Unavailable' if not math.isfinite(value) else (f'{value:.0f}' if key in ('tumor_area', 'head_area', 'tumor_blob_count') else f'{value:.4f}')
        lines.append(f'{names.get(key, key)}: {shown}')
    return '\n'.join(lines)


def format_uncertainty(classification):
    u = classification.get('uncertainty')
    if u is None:
        return 'Unavailable: this SVM checkpoint was not trained with probability=True. Raw scores are not probabilities.'
    probabilities = '\n'.join(f'{c}: {p:.2%}' for c, p in u['probabilities'].items())
    flag = 'UNSURE' if u['unsure'] else 'Not flagged unsure'
    comparison = f"Top two: {u['predicted']} ({u['confidence']:.2%}), {u['second_choice']} ({u['second_confidence']:.2%})"
    return (f"{flag}\n{comparison}\nMargin: {100*u['margin']:.2f} percentage points (cutoff: {100*u['cutoff']:.0f})\n\n{probabilities}"
            '\n\nExperimental class probabilities, not clinical confidence or mask IoU.')


def empty_results():
    # Classification, decision scores, uncertainty, geometry, markdown, mask,
    # overlay, report download, analysis state, chat history.
    return '', '', '', '', '', None, None, None, None, []


def process_uploaded_image(image, api_key, pipeline, max_tokens=1024):
    if image is None:
        values = list(empty_results())
        values[4] = 'Please upload an image.'
        return tuple(values)
    result = pipeline.predict(image, generate_text=False)
    classification = result['classification']
    scores = '\n'.join(f'{key}: {value:.4f}' for key, value in classification['decision_scores'].items())
    if classification.get('decision_label', classification['label']) != classification['label']:
        scores += f"\n\nSVC.predict: {classification['decision_label']}; displayed label uses P3 probability argmax."
    metrics = format_geometry(result['geometric_properties'])
    mask = result['segmentation']
    overlay = make_overlay(image, mask)
    interpretation, page, facts = make_report(image, result, api_key, max_tokens=max_tokens)
    # Only facts are retained for the interactive assistant, never image bytes or keys.
    return (classification['label'], scores, format_uncertainty(classification), metrics,
            interpretation, mask, overlay, save_report(page), facts, [])


def chat(message, history, analysis_state, api_key, max_tokens=256):
    if analysis_state is None:
        return 'Please upload and analyze an MRI image first.'
    if not api_key or not api_key.strip():
        return 'Please enter your Gemini API key.'
    prompt = ('Answer the question using only these experimental MRI model outputs. '
              'Warn that they are not a diagnosis or reliable clinical findings. '
              'Do not invent findings, confidence or treatments. Refer to a qualified clinician. '
              'Image locations are not anatomical laterality. '
              f'Analysis facts: {analysis_state}. User question: {message}. '
              f'Do not exceed {max_tokens} tokens; use complete sentences.')
    try:
        from pipeline.llm import GeminiLLM
        return GeminiLLM(api_key=api_key.strip()).generate(prompt, max_tokens=max_tokens) or 'No response returned.'
    except Exception:
        return 'AI response unavailable. Check your Gemini API key or service availability.'


def image_data_url(image):
    if image is None:
        return ''
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')


# Browser-side clipboard writes must occur on the user's click, not on the server.
COPY_IMAGE_JS = """async (data) => {
    if (!data) return 'Choose an example first.';
    try {
        if (!navigator.clipboard || !window.ClipboardItem) throw Error('Clipboard unsupported');
        const bytes = Uint8Array.from(atob(data.split(',')[1]), c => c.charCodeAt(0));
        const blob = new Blob([bytes], {type: 'image/png'});
        await navigator.clipboard.write([new ClipboardItem({'image/png': blob})]);
        return 'Example copied to clipboard.';
    } catch (e) {
        return 'Clipboard access unavailable. Use the example image download icon instead.';
    }
}"""


def create_interface(pipeline, max_tokens=256):
    examples = RandomExamples(BASE_DIR)
    with gr.Blocks(title='Brain Tumor Segmentation', delete_cache=(3600, 3600)) as demo:
        gr.Markdown('''# 🧠 Brain Tumor Classification and Segmentation with DINO ViT and SA-TransUNet
Upload a 2D MRI image for experimental analysis: glioma, meningioma, pituitary tumor, or no tumor.

**Supported formats:** Conventional 2D images supported by Pillow (PNG, JPEG, TIFF, BMP, WebP). DINO uses 224×224 RGB; SA-TransUNet uses 256×256 grayscale. Geometry refers to the 2D pixel grid.

**Disclaimer:** Research and education only. Not a diagnosis or reliable clinical findings. Do not upload identifiable patient data. If a Gemini key is supplied, the key reaches the application server and only analysis facts and questions are sent to Gemini. Do not enter sensitive information.''')
        gr.Markdown(f"**Active SVM checkpoint:** `{getattr(pipeline, 'checkpoint_name', 'custom')}`. P3 probability argmax is used when supported; otherwise the original SVM prediction is used.")
        gr.Markdown('### 📋 Try Example Images')
        with gr.Row():
            example_view = gr.Image(type='pil', format='png', label='Random BRISC test image', height=250, interactive=False)
            with gr.Column():
                random_btn = gr.Button('Get random example')
                copy_btn = gr.Button('Copy example image to clipboard')
                example_label = gr.Textbox(label='Actual dataset label', interactive=False)
                example_status = gr.Textbox(label='Example status', interactive=False)
        example_data = gr.Textbox(visible=False)
        with gr.Row():
            with gr.Column():
                input_image = gr.Image(type='pil', format='png', label='Upload MRI Image', height=300, sources=['upload', 'clipboard'])
                api_key_input = gr.Textbox(label='Gemini API Key (optional)', type='password', placeholder='Enter your Gemini API key')
                gr.Markdown("Don't have a key? [Create a Gemini API key](https://aistudio.google.com/docs/api-key).")
                with gr.Accordion('Optional image transformations', open=False):
                    rotation = gr.Radio([0, 10, 20], value=20, label='Random rotation range (± degrees)')
                    gamma = gr.Checkbox(value=True, label='Random gamma correction (P2 range)')
                    direction = gr.Radio(['None', 'Horizontal', 'Vertical', 'Both'], value='None', label='Random translation direction')
                    percent = gr.Slider(0, 5, value=3, step=0.5, label='Maximum translation (% of image size)')
                    with gr.Row():
                        transform_btn = gr.Button('Transform input')
                        restore_btn = gr.Button('Restore original')
                    transform_info = gr.Textbox(label='Applied transformations', interactive=False)
                process_btn = gr.Button('🔬 Analyze Image', variant='primary')
            with gr.Column():
                classification_output = gr.Textbox(label='Predicted Classification', interactive=False)
                scores_output = gr.Textbox(label='SVM Decision Scores (not probabilities)', lines=4, interactive=False)
                uncertainty_output = gr.Textbox(label='Classification Uncertainty', lines=7, interactive=False)
                geometry_output = gr.Textbox(label='Tumor Geometric Properties', lines=6, interactive=False)
        gr.Markdown('### 📊 Analysis Results')
        analysis_output = gr.Markdown()
        report_output = gr.File(label='Download MRI report (HTML)', interactive=False)
        gr.Markdown('### Segmentation Results')
        with gr.Row():
            result_output = gr.Image(format='png', label='🎯 Segmentation Overlay', height=250, interactive=False)
            mask_output = gr.Image(format='png', label='Tumor Segmentation Mask', height=250, interactive=False)
        with gr.Accordion('See intermediate results', open=False):
            intermediate_btn = gr.Button('Show intermediate results')
            with gr.Row():
                original_view = gr.Image(format='png', label='Original input', height=220, interactive=False)
                transformed_view = gr.Image(format='png', label='Current (possibly transformed) input', height=220, interactive=False)
                vit_view = gr.Image(format='png', label='ViT preprocessed RGB view', height=220, interactive=False)
                seg_view = gr.Image(format='png', label='SA-TransUNet preprocessed grayscale view', height=220, interactive=False)
            intermediate_info = gr.Markdown()
        original_state = gr.State(None)
        analysis_state = gr.State(None)
        gr.Markdown('### Interactive AI Assistant')
        chatbot = gr.Chatbot(height=450)
        question = gr.Textbox(placeholder='Ask a question about the MRI analysis...', label='Question')
        send = gr.Button('Send')
        chat_clear = gr.Button('Clear chat')

        analysis_outputs = [classification_output, scores_output, uncertainty_output, geometry_output,
                            analysis_output, mask_output, result_output, report_output, analysis_state, chatbot]
        intermediate_outputs = [original_view, transformed_view, vit_view, seg_view, intermediate_info]
        def clear_intermediate():
            return None, None, None, None, ''
        def new_input(image):
            return (image.copy() if image is not None else None, '', *empty_results(), *clear_intermediate())
        # User edits only; random/transform/restore callbacks explicitly reset all dependent state.
        input_image.input(new_input, inputs=[input_image], outputs=[original_state, transform_info, *analysis_outputs, *intermediate_outputs], concurrency_id='mri_state')

        def random_example():
            try:
                image, label = examples.random_image()
            except Exception as exc:
                # Do not discard the current user's scan or existing report on a dataset error.
                return (gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(),
                        f'Example unavailable: {exc}', *([gr.skip()] * (1 + len(analysis_outputs) + len(intermediate_outputs))))
            return (image, image.copy(), image.copy(), label, image_data_url(image),
                    'Loaded into MRI input. Click Analyze Image when ready.', '', *empty_results(), *clear_intermediate())
        random_btn.click(random_example, outputs=[input_image, original_state, example_view, example_label, example_data,
                                                 example_status, transform_info, *analysis_outputs, *intermediate_outputs], concurrency_id='mri_state')
        copy_btn.click(fn=None, inputs=[example_data], outputs=[example_status], js=COPY_IMAGE_JS, queue=False)

        def apply_transform(image, original, rot, gam, shift, pct):
            if image is None:
                raise gr.Error('Upload or choose an example first.')
            original = original if original is not None else image.copy()
            # Every click transforms the original, not a previously augmented copy.
            transformed, details = transform_image(original, rot, gam, shift, pct)
            return transformed, original, details, *empty_results(), *clear_intermediate()
        def restore(image, original):
            if original is None:
                original = image
            return original, original, '', *empty_results(), *clear_intermediate()
        mutation_outputs = [input_image, original_state, transform_info, *analysis_outputs, *intermediate_outputs]
        transform_btn.click(apply_transform, [input_image, original_state, rotation, gamma, direction, percent], mutation_outputs, concurrency_id='mri_state')
        restore_btn.click(restore, [input_image, original_state], mutation_outputs, concurrency_id='mri_state')

        def preview(image, original):
            if image is None:
                raise gr.Error('Upload or choose an example first.')
            dino_image, details = vit_preview(pipeline.classifier.extractor, image)
            seg_image = segmentation_preview(pipeline.segmenter, image) if pipeline.segmenter is not None else None
            return (original if original is not None else image, image, dino_image, seg_image,
                    details + '\n\nSegmentation preview reverses grayscale normalization for display; preview does not run segmentation.')
        intermediate_btn.click(preview, [input_image, original_state], intermediate_outputs, concurrency_id='mri_state')
        # Clear stale results first, even if inference subsequently errors.
        def analyze(image, key):
            yield empty_results()
            yield process_uploaded_image(image, key, pipeline, max_tokens=max(1024, max_tokens))
        process_btn.click(analyze, [input_image, api_key_input], analysis_outputs, concurrency_id='mri_state')

        def respond(message, history, state, key):
            if not message or not message.strip():
                return '', history or []
            answer = chat(message, history, state, key, max_tokens)
            return '', (history or []) + [{'role': 'user', 'content': message}, {'role': 'assistant', 'content': answer}]
        for trigger in (send.click, question.submit):
            trigger(respond, [question, chatbot, analysis_state, api_key_input], [question, chatbot], concurrency_id='mri_state')
        chat_clear.click(lambda: [], outputs=chatbot, concurrency_id='mri_state')
    return demo


if __name__ == '__main__':
    pipeline = initialize_pipeline()
    demo = create_interface(pipeline, max_tokens=256)
    demo.launch(share=os.environ.get('GRADIO_SHARE', 'True').lower() == 'true', quiet=True)
