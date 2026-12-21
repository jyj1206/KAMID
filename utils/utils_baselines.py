import json

from .utils_io import normalize_classifier_metadata, resolve, sha256

BASELINES = ('wiener', 'hqs')


def apply_parameters(model, parameters):
    checked = type(model)(**parameters)
    for key in parameters:
        setattr(model, key, getattr(checked, key))


def load_baseline_selection(path, config, kernel_metadata, classifier_metadata):
    selected = json.loads(resolve(path).read_text())
    name = config['model']['name']
    if selected['kernel'] != kernel_metadata:
        raise ValueError('Validation-selected settings use a different kernel pool.')
    if selected['assignments_sha256'] != sha256(resolve(config['dataset']['assignments'])):
        raise ValueError('Validation-selected settings use different assignments.')
    if selected['selection'] == 'classifier' and normalize_classifier_metadata(
        selected['classifier']
    ) != normalize_classifier_metadata(classifier_metadata):
        raise ValueError('Validation-selected settings use a different classifier.')
    if selected['selection'] not in ('oracle', 'classifier'):
        raise ValueError('Baseline settings must be selected with recorded or classifier labels.')
    if selected.get('model', name) != name:
        raise ValueError('The selected baseline model differs from the test model.')
    if 'parameters' not in selected and name == 'wiener':
        selected['parameters'] = {'eta': selected['eta'], 'padding': selected['padding']}
    return selected
