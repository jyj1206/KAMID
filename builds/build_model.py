from models.hqs import HQSFilter
from models.kamid import KAMID
from models.wiener import WienerFilter


def build_deblur_model(config):
    model = config['model']
    if model['name'] == 'wiener':
        return WienerFilter(**model['args'])
    if model['name'] == 'hqs':
        return HQSFilter(**model['args'])
    if model['name'] not in ('kamid', 'nafnet'):
        raise ValueError(f'Unknown restoration model: {model["name"]}')
    return KAMID(conditioning=model['name'] == 'kamid', **model['args'])
