"""Open-ended dialogue formatting; the frozen multiple-choice protocol is unchanged."""
from copy import deepcopy

from .pipeline import Pipeline


def dialogue_config(config):
    """Qwen JSON mode prevents unescaped quotations in Chinese dialogue."""
    result = deepcopy(config)
    for name in config.get('interactive_json_mode_providers', ['qwen']):
        if name in result['providers']:
            result['providers'][name].setdefault('extra_body', {})['response_format'] = {'type': 'json_object'}
    return result


class InteractivePipeline(Pipeline):
    def answer_messages(self, state, correction=None):
        messages = super().answer_messages(state, correction)
        if not state.get('answers'):
            messages[0]['content'] += (
                ' This is an open-ended conversation with no answer options. '
                'Set answer_index to JSON null. Answer concisely in the user\'s language. '
                'Return one strictly valid JSON object without Markdown fences. '
                'Escape double quotes inside JSON strings; in Chinese prose prefer '
                'Chinese quotation marks. Never put unescaped ASCII double quotes '
                'inside the answer string.'
            )
        return messages
