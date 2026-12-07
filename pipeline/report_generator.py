"""Adapted from P3/report_generator.ipynb: facts -> Gemini JSON -> HTML report.

Reuse the single pipeline result; never reload models or send MRI pixels to Gemini.
"""
import base64
import html
import io
import json
import math
from pathlib import Path
from tempfile import mkdtemp
from PIL import Image

CLASS_NAMES = {'glioma': 'glioma', 'meningioma': 'meningioma',
               'pituitary': 'pituitary tumor', 'no_tumor': 'no tumor'}
TRUSTED_LINKS = {
    'glioma': [('National Cancer Institute: Adult brain tumors (includes gliomas)', 'https://www.cancer.gov/types/brain/patient/adult-brain-treatment-pdq'),
               ('MedlinePlus: Primary brain tumors in adults', 'https://medlineplus.gov/ency/article/007222.htm')],
    'meningioma': [('National Cancer Institute: Meningioma', 'https://www.cancer.gov/rare-brain-spine-tumor/tumors/meningioma'),
                   ('MedlinePlus: Brain tumors', 'https://medlineplus.gov/braintumors.html')],
    'pituitary': [('National Cancer Institute: Pituitary tumors', 'https://www.cancer.gov/types/pituitary'),
                  ('MedlinePlus: Pituitary tumors', 'https://medlineplus.gov/pituitarytumors.html')],
    'no_tumor': [('National Cancer Institute: Brain tumors', 'https://www.cancer.gov/types/brain'),
                 ('MedlinePlus: Brain tumors', 'https://medlineplus.gov/braintumors.html')],
}
DISCLAIMER = ('This report is for research and education only. Experimental model outputs '
              'are not a medical diagnosis or reliable clinical findings. A qualified clinician '
              'should review any MRI results.')


def describe_location(center_x, center_y):
    if not math.isfinite(center_x) or not math.isfinite(center_y):
        return None
    vertical = 'upper' if center_y < 1/3 else 'lower' if center_y > 2/3 else 'middle'
    horizontal = 'left' if center_x < 1/3 else 'right' if center_x > 2/3 else 'center'
    return 'center' if vertical == 'middle' and horizontal == 'center' else vertical + ' ' + horizontal


def build_facts(result):
    classification = result['classification']
    uncertainty = classification.get('uncertainty')
    mask = result['segmentation']
    geometry = result['geometric_properties']
    facts = {'model_result': CLASS_NAMES.get(classification['label'], classification['label']),
             'model_confidence_percent': None, 'second_choice': None,
             'second_choice_percent': None, 'model_is_unsure': None,
             'probability_margin_percentage_points': None,
             'tumor_outline_drawn': bool(mask is not None and mask.getbbox()),
             'segmentation_performed': mask is not None}
    if uncertainty is not None:
        facts.update(model_confidence_percent=round(100 * uncertainty['confidence'], 2),
                     second_choice=CLASS_NAMES.get(uncertainty['second_choice'], uncertainty['second_choice']),
                     second_choice_percent=round(100 * uncertainty['second_confidence'], 2),
                     model_is_unsure=bool(uncertainty['unsure']),
                     probability_margin_percentage_points=round(100 * uncertainty['margin'], 2))
    if facts['tumor_outline_drawn'] and geometry is not None:
        ratio = float(geometry['tumor_to_head_ratio'])
        facts.update(tumor_size_percent_of_head=round(100 * ratio, 1) if math.isfinite(ratio) else None,
                     number_of_tumor_regions=int(geometry['tumor_blob_count']),
                     tumor_location_in_image=describe_location(float(geometry['tumor_center_x']),
                                                               float(geometry['tumor_center_y'])))
    return facts


SYSTEM_PROMPT = '''You write short, kind, plain-language English reports about experimental brain MRI model outputs.
Rules:
- Use ONLY the facts in the JSON. Do not add numbers, measurements, or findings.
- You may give one general sentence about the tumor type, but do not guess grade, cause or outlook, or recommend treatments.
- If model_is_unsure is true, say the model was unsure between the two choices, give both percentages, and recommend radiologist review.
- If model_is_unsure is null, state uncertainty is unavailable; do not invent confidence or imply certainty.
- SVM probabilities are experimental model estimates, not clinical confidence or segmentation accuracy.
- If model_result is no tumor, say the model predicted no tumor, but it cannot rule out disease.
- A missing or empty predicted outline does not establish absence of tumor.
- Location is a position in the picture, not a side of the body. Size is a 2D pixel-area ratio, not volume; regions are connected mask components, not confirmed tumor counts.
- Do not include links or URLs. State the research-only medical disclaimer.
Return JSON with exactly these keys: summary (2-3 sentences), what_this_means (2-4 sentences), next_steps (list of 2-4 strings), questions_for_doctor (list of 2-4 strings).'''


def ask_gemini(facts, api_key, max_tokens=1024):
    from google.genai import types
    from .llm import GeminiLLM
    llm = GeminiLLM(api_key=api_key.strip())  # reuse the app's existing model configuration
    response = llm.client.models.generate_content(
        model=llm.GEMINI_MODEL,
        contents='Facts about this scan:\n' + json.dumps(facts, indent=2, allow_nan=False),
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.2,
                                           response_mime_type='application/json', max_output_tokens=max_tokens))
    report = json.loads(response.text)
    if not isinstance(report, dict):
        raise ValueError('Gemini report is not an object.')
    for name in ('summary', 'what_this_means'):
        if not isinstance(report.get(name), str) or not report[name].strip():
            raise ValueError(f'Invalid report field: {name}')
    for name in ('next_steps', 'questions_for_doctor'):
        if not isinstance(report.get(name), list) or not all(isinstance(s, str) for s in report[name]):
            raise ValueError(f'Invalid report field: {name}')
    return report


def fallback_report(facts):
    summary = f"The experimental model predicted {facts['model_result']}. "
    if facts['model_is_unsure'] is None:
        summary += 'Classification uncertainty is unavailable for this checkpoint.'
    elif facts['model_is_unsure']:
        summary += (f"It was flagged unsure: {facts['model_confidence_percent']}% versus "
                    f"{facts['second_choice_percent']}% for {facts['second_choice']}.")
    else:
        summary += 'The probability margin did not trigger the experimental uncertainty flag.'
    if facts['tumor_outline_drawn']:
        meaning = 'The model produced a predicted outline; measurements refer only to the 2D pixel grid.'
    elif facts['segmentation_performed']:
        meaning = 'The segmenter produced no retained outline. This cannot rule out disease.'
    else:
        meaning = 'Segmentation was not run. This cannot rule out disease.'
    return {'summary': summary, 'what_this_means': meaning,
            'next_steps': ['Ask a qualified clinician to review the original MRI.'],
            'questions_for_doctor': ['What do the full MRI series and radiology report show?']}


def make_overlay(image, mask):
    if mask is None:
        return None
    original = image.convert('RGB')
    color = Image.new('RGB', original.size, 'red')
    return Image.composite(Image.blend(original, color, 0.4), original, mask.convert('L'))


def trusted_links(result):
    classification = result['classification']
    links = list(TRUSTED_LINKS.get(classification['label'], []))
    u = classification.get('uncertainty')
    if u is not None and u['unsure']:
        for link in TRUSTED_LINKS.get(u['second_choice'], []):
            if link not in links:
                links.append(link)
    return links


def report_markdown(report, result, note=''):
    text = ('### Summary\n' + report['summary'] + '\n\n### What this means\n' + report['what_this_means']
            + '\n\n### Next steps\n' + '\n'.join('- ' + s for s in report['next_steps'])
            + '\n\n### Questions for your doctor\n' + '\n'.join('- ' + s for s in report['questions_for_doctor'])
            + '\n\n### Trusted information\n' + '\n'.join(f'- [{name}]({url})' for name, url in trusted_links(result))
            + '\n\n**Medical Disclaimer:** ' + DISCLAIMER)
    return (note + '\n\n' if note else '') + text


def _png_data(image):
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    return base64.b64encode(buffer.getvalue()).decode('ascii')


def render_report(image, result, facts, report, note=''):
    """Self-contained HTML: same scan, same cleaned mask, escaped text and curated links."""
    e = lambda value: html.escape(str(value), quote=True)
    overlay = make_overlay(image, result['segmentation'])
    shown = image if overlay is None else overlay
    if facts['tumor_outline_drawn']:
        caption = 'Predicted outline (red)'
    elif facts['segmentation_performed']:
        caption = 'No retained predicted outline'
    else:
        caption = 'Segmentation not performed'
    def make_list(items):
        return ''.join(f'<li>{e(item)}</li>' for item in items)
    warning = ('<p style="background:#fff3cd;padding:10px">The experimental model was flagged unsure.</p>'
               if facts['model_is_unsure'] else '')
    fact_rows = ''.join(f'<tr><th>{e(k.replace("_", " "))}</th><td>{e(v if v is not None else "Unavailable")}</td></tr>'
                        for k, v in facts.items())
    links = ''.join(f'<li><a href="{e(url)}">{e(name)}</a></li>' for name, url in trusted_links(result))
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><title>MRI report</title>
<style>body{{font:16px/1.5 Arial,sans-serif;max-width:820px;margin:24px auto;padding:0 16px;color:#222}} .images{{display:flex;gap:16px}} figure{{width:50%;margin:0}} img{{width:100%;height:auto}} th,td{{text-align:left;padding:5px 10px;border-bottom:1px solid #ddd}} </style></head><body>
<h1>Brain MRI report</h1><p><b>Research and education only</b></p>{warning}<p>{e(note)}</p>
<div class="images"><figure><img alt="Analyzed MRI" src="data:image/png;base64,{_png_data(image)}"><figcaption>Analyzed MRI</figcaption></figure>
<figure><img alt="Predicted mask overlay" src="data:image/png;base64,{_png_data(shown)}"><figcaption>{e(caption)}</figcaption></figure></div>
<h2>Model results</h2><table>{fact_rows}</table><h2>Summary</h2><p>{e(report['summary'])}</p>
<h2>What this means</h2><p>{e(report['what_this_means'])}</p><h2>Next steps</h2><ul>{make_list(report['next_steps'])}</ul>
<h2>Questions to ask your doctor</h2><ul>{make_list(report['questions_for_doctor'])}</ul>
<h2>Trusted information</h2><ul>{links}</ul><hr><p><b>Medical Disclaimer:</b> {e(DISCLAIMER)}</p></body></html>'''


def make_report(image, result, api_key='', max_tokens=1024):
    facts = build_facts(result)
    note = 'Local report (no Gemini API key supplied).'
    report = fallback_report(facts)
    if api_key and api_key.strip():
        try:
            report = ask_gemini(facts, api_key, max_tokens=max_tokens)
            note = 'Gemini-assisted experimental report.'
        except Exception:
            note = 'Gemini report unavailable; showing a local report. Check API key or service availability.'
    return report_markdown(report, result, note), render_report(image, result, facts, report, note), facts


def save_report(page):
    path = Path(mkdtemp(prefix='nxgen_report_')) / 'mri_report.html'
    path.write_text(page, encoding='utf-8')
    return str(path)
