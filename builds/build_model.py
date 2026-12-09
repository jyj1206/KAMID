from models.kamir import KAMIR
from models.wiener import WienerFilter


def build_deblur_model(config):
    model = config['model']
    if model['name'] == 'wiener':
        return WienerFilter(**model['args'])
    if model['name'] not in ('kamir', 'nafnet'):
        raise ValueError(f'Unknown restoration model: {model["name"]}')
    return KAMIR(conditioning=model['name'] == 'kamir', **model['args'])
