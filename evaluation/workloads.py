"""Question files and conversation histories."""
import hashlib
import json
from pathlib import Path


class Workload:
    """Questions written by evaluation/prepare.py, one JSON object per line.

    Every method continues a multi-turn conversation from its own earlier answers.
    """

    def __init__(self, path, target):
        self.path = Path(path)
        self.rows = [json.loads(line) for line in self.path.read_text(encoding='utf-8').splitlines() if line.strip()]
        self.sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()
        # Qwen3 runs in non-thinking mode.
        self.template = {'enable_thinking': False} if target == 'qwen' else {}

    def question(self, i, turn, history):
        q = self.rows[i]
        if len(history) != turn:
            raise ValueError('the conversation history does not match the turn')
        messages = [dict(role='system', content=q['system_prompt'])] if q.get('system_prompt') else []
        for n in range(turn):
            messages += [dict(role='user', content=q['turns'][n]), dict(role='assistant', content=history[n])]
        messages.append(dict(role='user', content=q['turns'][turn]))
        return dict(question_id=f"{q['question_id']}/turn{turn}", task=q['task'], group=q['group'],
                    messages=messages, turns=[q['turns'][turn]], max_new_tokens=q['max_new_tokens'],
                    prompt_protocol=dict(date_string=q['date_string'], chat_template_kwargs=self.template))
