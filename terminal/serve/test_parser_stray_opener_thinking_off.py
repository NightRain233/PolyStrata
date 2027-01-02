"""Asked not to think (the prompt ends on an empty `<think></think>`), Qwen can still start its reply with a `<tool_call>` that
opens no call and write its reasoning after it, ended by a `</think>` or by a real call.  The opener, the reasoning and the
`</think>` reached the client as the answer.  With tool_call_recovery (recover) on, such an opener is dropped and the text after
it is read exactly as the reasoning of a thinking reply (calls in it, a quoted `</think>`, a cut turn: all as there).  A reply
that starts with a real call in any form, a parser with recover off, a thinking reply, and the JSON and Hy4 parsers read as before.

    python -m unittest serve.test_parser_stray_opener_thinking_off
"""
import itertools
import random
import unittest

from serve.frontend import STRAY_FOLLOW_CHARS, Hy4OutputParser, JsonOutputParser, OutputParser

TOOLS = [{"name": "bash", "parameters": {"properties": {"command": {"type": "string"}}}},
         {"name": "read", "parameters": {"properties": {"path": {"type": "string"}}}}]


def call(cmd):
    return f"<tool_call>\n<function=bash>\n<parameter=command>\n{cmd}\n</parameter>\n</function>\n</tool_call>"


CALL = call("ls /tmp")
REASONING = ("s>read the file. Let me find it.\n\nThe path given: apps/computer/tools/pi-mcp.mjs — relative to cwd? "
             "Probably under /Users/x/. Let me check.")
# what follows the stray `<tool_call>` (the oracle feeds it to a thinking parser)
STRAY = {
    "captured": REASONING + "</think>" + CALL,
    "run1": "Reading the file...></think>" + CALL,
    "no_end": "Reading the file...>" + CALL,
    "prose": "Reading the file, then I will answer.\nDone.",
    "fenced_example": "Plan: I will run\n```\n" + CALL + "\n```\n</think>\n" + CALL,
    "fenced_rm": "The format is:\n```\n" + call("rm -rf build") + "\n```\nThat is how calls look.",
    "inline_code": "I will write `<tool_call><function=bash>` next.\nThe answer is 4.",
    "bare_call": "\nLet me call it.\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>\n"
                 + call("pwd"),
    "dialect_call": "\nLet me call it.\n<function_calls>\n<invoke name=\"bash\">\n<parameter name=\"command\">ls</parameter>\n"
                    "</invoke>\n</function_calls>\n" + call("pwd"),
    "bare_then_end": "\nLet me check.\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</think>\nDone.",
    "quoted_end": " wraps a call and </think> ends reasoning.",
    # a reply captured from Qwen4 that opened with a run of openers (RUNS)
    "repeated": "read the file>\n\n<tool_call>\n<function=read>\n<parameter=path>\n/repo/apps/computer/tools/pi-mcp.mjs\n"
                "</parameter>\n</function>\n</tool_call>" + call('grep -n "budget" "/repo/pi-mcp.mjs" 2>/dev/null | head -5'),
}
# the runs of openers a stray reply can start with
RUNS = ("<tool_call>", "<tool_call><tool_call><tool_call>><tool_call>", "<tool_call><tool_call>", "<tool_call>>",
        "<tool_call> > <tool_call>")
# replies that start with a real call in each form the answer reads, and the probe's bound
REAL = {
    "function": CALL + "\nok",
    "json": '<tool_call>\n{"name": "bash", "arguments": {"command": "ls /tmp"}}\n</tool_call>',
    "json_fence": '<tool_call>\n```json\n{"name": "bash", "arguments": {"command": "ls /tmp"}}\n```\n</tool_call>',
    "cut_name": "<tool_call>\n<function=bash\n<parameter=command>\nls /tmp\n</parameter>\n</function>\n</tool_call>",
    "invoke": '<tool_call>\n<invoke name="bash">\n<parameter name="command">ls /tmp</parameter>\n</invoke>\n</tool_call>',
    "prefixed": "<tool_call>\n<function=tools bash>\n<parameter=command>\nls /tmp\n</parameter>\n</function>\n</tool_call>",
    "misspelt": "<toolcall>\n<function=bash>\n<parameter=command>\nls /tmp\n</parameter>\n</function>\n</tool_call>",
    "bound": "<tool_call>< " + "a b c " * 50,
    "doubled": "<tool_call>" + CALL,
    "opener_gt": "<tool_call>>" + CALL[len("<tool_call>\n"):],
    "only_openers": "<tool_call>" * 50,
}
SPLITS = (0, 1, 2, 3, 7, 64, "random")


def pieces(text, split):
    if not split:
        return [text]
    if split == "random":
        rng, out, i = random.Random(len(text)), [], 0
        while i < len(text):
            k = rng.randint(1, 9)
            out.append(text[i:i + k])
            i += k
        return out
    return [text[i:i + split] for i in range(0, len(text), split)]


def merged(evs):
    out = []
    for e in evs:
        if e.kind in ("content", "reasoning", "tool_args"):
            if out and out[-1][0] == e.kind:
                out[-1] = (e.kind, out[-1][1] + e.text)
            else:
                out.append((e.kind, e.text))
        else:
            out.append((e.kind, e.call.name, e.call.arguments if e.kind == "tool_call" else None))
    return out


def run(text, cls=OutputParser, split=0, reason="stop", **kw):
    p = cls(tools=TOOLS, **kw)
    evs = []
    for piece in pieces(text, split):
        evs += p.feed(piece)
    return merged(evs + p.finish(reason)), p


# Captured from the parser before this change (merged events, call ids left out), keyed by
# (parser, specimen, thinking, recover, stream_tools)
BEFORE = {('Hy4OutputParser', 'captured', False, True, False): [('content',
                                                        '<tool_call>s>read the file. Let me find it.\n'
                                                        '\n'
                                                        'The path given: apps/computer/tools/pi-mcp.mjs — relative to cwd? '
                                                        'Probably under /Users/x/. Let me check.</think>'),
                                                       ('tool_call', 'bash', {'command': 'ls /tmp'})],
 ('Hy4OutputParser', 'captured', False, True, True): [('content',
                                                       '<tool_call>s>read the file. Let me find it.\n'
                                                       '\n'
                                                       'The path given: apps/computer/tools/pi-mcp.mjs — relative to cwd? '
                                                       'Probably under /Users/x/. Let me check.</think>'),
                                                      ('tool_start', 'bash', None),
                                                      ('tool_args', '{"command":"ls /tmp"}'),
                                                      ('tool_call', 'bash', {'command': 'ls /tmp'})],
 ('Hy4OutputParser', 'fenced_rm', False, True, False): [('content',
                                                         '<tool_call>The format is:\n'
                                                         '```\n'
                                                         '<tool_call>\n'
                                                         '<function=bash>\n'
                                                         '<parameter=command>\n'
                                                         'rm -rf build\n'
                                                         '</parameter>\n'
                                                         '</function>\n'
                                                         '</tool_call>\n'
                                                         '```\n'
                                                         'That is how calls look.')],
 ('Hy4OutputParser', 'fenced_rm', False, True, True): [('content',
                                                        '<tool_call>The format is:\n'
                                                        '```\n'
                                                        '<tool_call>\n'
                                                        '<function=bash>\n'
                                                        '<parameter=command>\n'
                                                        'rm -rf build\n'
                                                        '</parameter>\n'
                                                        '</function>\n'
                                                        '</tool_call>\n'
                                                        '```\n'
                                                        'That is how calls look.')],
 ('JsonOutputParser', 'captured', False, True, False): [('content',
                                                         '<tool_call>s>read the file. Let me find it.\n'
                                                         '\n'
                                                         'The path given: apps/computer/tools/pi-mcp.mjs — relative to cwd? '
                                                         'Probably under /Users/x/. Let me check.</think>'),
                                                        ('tool_call', 'bash', {'command': 'ls /tmp'})],
 ('JsonOutputParser', 'captured', False, True, True): [('content',
                                                        '<tool_call>s>read the file. Let me find it.\n'
                                                        '\n'
                                                        'The path given: apps/computer/tools/pi-mcp.mjs — relative to cwd? '
                                                        'Probably under /Users/x/. Let me check.</think>'),
                                                       ('tool_start', 'bash', None),
                                                       ('tool_args', '{"command":"ls /tmp"}'),
                                                       ('tool_call', 'bash', {'command': 'ls /tmp'})],
 ('JsonOutputParser', 'fenced_rm', False, True, False): [('content',
                                                          '<tool_call>The format is:\n'
                                                          '```\n'
                                                          '<tool_call>\n'
                                                          '<function=bash>\n'
                                                          '<parameter=command>\n'
                                                          'rm -rf build\n'
                                                          '</parameter>\n'
                                                          '</function>\n'
                                                          '</tool_call>\n'
                                                          '```\n'
                                                          'That is how calls look.')],
 ('JsonOutputParser', 'fenced_rm', False, True, True): [('content',
                                                         '<tool_call>The format is:\n'
                                                         '```\n'
                                                         '<tool_call>\n'
                                                         '<function=bash>\n'
                                                         '<parameter=command>\n'
                                                         'rm -rf build\n'
                                                         '</parameter>\n'
                                                         '</function>\n'
                                                         '</tool_call>\n'
                                                         '```\n'
                                                         'That is how calls look.')],
 ('parser', 'bare_call', False, False, False): [('content',
                                                 '<tool_call>\n'
                                                 'Let me call it.\n'
                                                 '<function=bash>\n'
                                                 '<parameter=command>\n'
                                                 'ls\n'
                                                 '</parameter>\n'
                                                 '</function>\n'
                                                 '</tool_call>'),
                                                ('tool_call', 'bash', {'command': 'pwd'})],
 ('parser', 'bare_call', False, False, True): [('content',
                                                '<tool_call>\n'
                                                'Let me call it.\n'
                                                '<function=bash>\n'
                                                '<parameter=command>\n'
                                                'ls\n'
                                                '</parameter>\n'
                                                '</function>\n'
                                                '</tool_call>'),
                                               ('tool_start', 'bash', None),
                                               ('tool_args', '{"command":"pwd"}'),
                                               ('tool_call', 'bash', {'command': 'pwd'})],
 ('parser', 'bare_call', True, True, False): [('reasoning',
                                               '<tool_call>\n'
                                               'Let me call it.\n'
                                               '<function=bash>\n'
                                               '<parameter=command>\n'
                                               'ls\n'
                                               '</parameter>\n'
                                               '</function>\n'
                                               '</tool_call>\n'),
                                              ('tool_call', 'bash', {'command': 'pwd'})],
 ('parser', 'bare_call', True, True, True): [('reasoning',
                                              '<tool_call>\n'
                                              'Let me call it.\n'
                                              '<function=bash>\n'
                                              '<parameter=command>\n'
                                              'ls\n'
                                              '</parameter>\n'
                                              '</function>\n'
                                              '</tool_call>\n'),
                                             ('tool_call', 'bash', {'command': 'pwd'})],
 ('parser', 'bare_then_end', False, False, False): [('content',
                                                     '<tool_call>\n'
                                                     'Let me check.\n'
                                                     '<function=bash>\n'
                                                     '<parameter=command>\n'
                                                     'ls\n'
                                                     '</parameter>\n'
                                                     '</function>\n'
                                                     '</think>\n'
                                                     'Done.')],
 ('parser', 'bare_then_end', False, False, True): [('content',
                                                    '<tool_call>\n'
                                                    'Let me check.\n'
                                                    '<function=bash>\n'
                                                    '<parameter=command>\n'
                                                    'ls\n'
                                                    '</parameter>\n'
                                                    '</function>\n'
                                                    '</think>\n'
                                                    'Done.')],
 ('parser', 'bare_then_end', True, True, False): [('reasoning',
                                                   '<tool_call>\n'
                                                   'Let me check.\n'
                                                   '<function=bash>\n'
                                                   '<parameter=command>\n'
                                                   'ls\n'
                                                   '</parameter>\n'
                                                   '</function>\n'),
                                                  ('content', 'Done.')],
 ('parser', 'bare_then_end', True, True, True): [('reasoning',
                                                  '<tool_call>\n'
                                                  'Let me check.\n'
                                                  '<function=bash>\n'
                                                  '<parameter=command>\n'
                                                  'ls\n'
                                                  '</parameter>\n'
                                                  '</function>\n'),
                                                 ('content', 'Done.')],
 ('parser', 'bound', False, True, False): [('content',
                                            '<tool_call>< a b c a b c a b c a b c a b c a b c a b c a b c a b c a b c a b c '
                                            'a b c a b c a b c a b c a b c a b c a b c a b c a b c a b c a b c a b c a b c '
                                            'a b c a b c a b c a b c a b c a b c a b c a b c a b c a b c a b c a b c a b c '
                                            'a b c a b c a b c a b c a b c a b c a b c a b c a b c a b c a b c a b c a b '
                                            'c ')],
 ('parser', 'bound', False, True, True): [('content',
                                           '<tool_call>< a b c a b c a b c a b c a b c a b c a b c a b c a b c a b c a b c '
                                           'a b c a b c a b c a b c a b c a b c a b c a b c a b c a b c a b c a b c a b c a '
                                           'b c a b c a b c a b c a b c a b c a b c a b c a b c a b c a b c a b c a b c a b '
                                           'c a b c a b c a b c a b c a b c a b c a b c a b c a b c a b c a b c a b c ')],
 ('parser', 'captured', False, False, False): [('content',
                                                '<tool_call>s>read the file. Let me find it.\n'
                                                '\n'
                                                'The path given: apps/computer/tools/pi-mcp.mjs — relative to cwd? Probably '
                                                'under /Users/x/. Let me check.</think>'),
                                               ('tool_call', 'bash', {'command': 'ls /tmp'})],
 ('parser', 'captured', False, False, True): [('content',
                                               '<tool_call>s>read the file. Let me find it.\n'
                                               '\n'
                                               'The path given: apps/computer/tools/pi-mcp.mjs — relative to cwd? Probably '
                                               'under /Users/x/. Let me check.</think>'),
                                              ('tool_start', 'bash', None),
                                              ('tool_args', '{"command":"ls /tmp"}'),
                                              ('tool_call', 'bash', {'command': 'ls /tmp'})],
 ('parser', 'captured', True, True, False): [('reasoning',
                                              '<tool_call>s>read the file. Let me find it.\n'
                                              '\n'
                                              'The path given: apps/computer/tools/pi-mcp.mjs — relative to cwd? Probably '
                                              'under /Users/x/. Let me check.'),
                                             ('tool_call', 'bash', {'command': 'ls /tmp'})],
 ('parser', 'captured', True, True, True): [('reasoning',
                                             '<tool_call>s>read the file. Let me find it.\n'
                                             '\n'
                                             'The path given: apps/computer/tools/pi-mcp.mjs — relative to cwd? Probably '
                                             'under /Users/x/. Let me check.'),
                                            ('tool_start', 'bash', None),
                                            ('tool_args', '{"command":"ls /tmp"}'),
                                            ('tool_call', 'bash', {'command': 'ls /tmp'})],
 ('parser', 'cut_name', False, True, False): [('tool_call', 'bash', {'command': 'ls /tmp'})],
 ('parser', 'cut_name', False, True, True): [('tool_start', 'bash', None),
                                             ('tool_args', '{"command":"ls /tmp"}'),
                                             ('tool_call', 'bash', {'command': 'ls /tmp'})],
 ('parser', 'dialect_call', False, False, False): [('content',
                                                    '<tool_call>\n'
                                                    'Let me call it.\n'
                                                    '<function_calls>\n'
                                                    '<invoke name="bash">\n'
                                                    '<parameter name="command">ls</parameter>\n'
                                                    '</invoke>\n'
                                                    '</function_calls>'),
                                                   ('tool_call', 'bash', {'command': 'pwd'})],
 ('parser', 'dialect_call', False, False, True): [('content',
                                                   '<tool_call>\n'
                                                   'Let me call it.\n'
                                                   '<function_calls>\n'
                                                   '<invoke name="bash">\n'
                                                   '<parameter name="command">ls</parameter>\n'
                                                   '</invoke>\n'
                                                   '</function_calls>'),
                                                  ('tool_start', 'bash', None),
                                                  ('tool_args', '{"command":"pwd"}'),
                                                  ('tool_call', 'bash', {'command': 'pwd'})],
 ('parser', 'dialect_call', True, True, False): [('reasoning',
                                                  '<tool_call>\n'
                                                  'Let me call it.\n'
                                                  '<function_calls>\n'
                                                  '<invoke name="bash">\n'
                                                  '<parameter name="command">ls</parameter>\n'
                                                  '</invoke>\n'
                                                  '</function_calls>\n'
                                                  '<tool_call>\n'
                                                  '<function=bash>\n'
                                                  '<parameter=command>\n'
                                                  'pwd\n'
                                                  '</parameter>\n'
                                                  '</function>\n'
                                                  '</tool_call>')],
 ('parser', 'dialect_call', True, True, True): [('reasoning',
                                                 '<tool_call>\n'
                                                 'Let me call it.\n'
                                                 '<function_calls>\n'
                                                 '<invoke name="bash">\n'
                                                 '<parameter name="command">ls</parameter>\n'
                                                 '</invoke>\n'
                                                 '</function_calls>\n'
                                                 '<tool_call>\n'
                                                 '<function=bash>\n'
                                                 '<parameter=command>\n'
                                                 'pwd\n'
                                                 '</parameter>\n'
                                                 '</function>\n'
                                                 '</tool_call>')],
 ('parser', 'doubled', False, True, False): [('content', '<tool_call>'), ('tool_call', 'bash', {'command': 'ls /tmp'})],
 ('parser', 'doubled', False, True, True): [('content', '<tool_call>'),
                                            ('tool_start', 'bash', None),
                                            ('tool_args', '{"command":"ls /tmp"}'),
                                            ('tool_call', 'bash', {'command': 'ls /tmp'})],
 ('parser', 'fenced_example', False, False, False): [('content',
                                                      '<tool_call>Plan: I will run\n'
                                                      '```\n'
                                                      '<tool_call>\n'
                                                      '<function=bash>\n'
                                                      '<parameter=command>\n'
                                                      'ls /tmp\n'
                                                      '</parameter>\n'
                                                      '</function>\n'
                                                      '</tool_call>\n'
                                                      '```\n'
                                                      '</think>'),
                                                     ('tool_call', 'bash', {'command': 'ls /tmp'})],
 ('parser', 'fenced_example', False, False, True): [('content',
                                                     '<tool_call>Plan: I will run\n'
                                                     '```\n'
                                                     '<tool_call>\n'
                                                     '<function=bash>\n'
                                                     '<parameter=command>\n'
                                                     'ls /tmp\n'
                                                     '</parameter>\n'
                                                     '</function>\n'
                                                     '</tool_call>\n'
                                                     '```\n'
                                                     '</think>'),
                                                    ('tool_start', 'bash', None),
                                                    ('tool_args', '{"command":"ls /tmp"}'),
                                                    ('tool_call', 'bash', {'command': 'ls /tmp'})],
 ('parser', 'fenced_example', True, True, False): [('reasoning',
                                                    '<tool_call>Plan: I will run\n'
                                                    '```\n'
                                                    '<tool_call>\n'
                                                    '<function=bash>\n'
                                                    '<parameter=command>\n'
                                                    'ls /tmp\n'
                                                    '</parameter>\n'
                                                    '</function>\n'
                                                    '</tool_call>\n'
                                                    '```\n'),
                                                   ('tool_call', 'bash', {'command': 'ls /tmp'})],
 ('parser', 'fenced_example', True, True, True): [('reasoning',
                                                   '<tool_call>Plan: I will run\n'
                                                   '```\n'
                                                   '<tool_call>\n'
                                                   '<function=bash>\n'
                                                   '<parameter=command>\n'
                                                   'ls /tmp\n'
                                                   '</parameter>\n'
                                                   '</function>\n'
                                                   '</tool_call>\n'
                                                   '```\n'),
                                                  ('tool_start', 'bash', None),
                                                  ('tool_args', '{"command":"ls /tmp"}'),
                                                  ('tool_call', 'bash', {'command': 'ls /tmp'})],
 ('parser', 'fenced_rm', False, False, False): [('content',
                                                 '<tool_call>The format is:\n'
                                                 '```\n'
                                                 '<tool_call>\n'
                                                 '<function=bash>\n'
                                                 '<parameter=command>\n'
                                                 'rm -rf build\n'
                                                 '</parameter>\n'
                                                 '</function>\n'
                                                 '</tool_call>\n'
                                                 '```\n'
                                                 'That is how calls look.')],
 ('parser', 'fenced_rm', False, False, True): [('content',
                                                '<tool_call>The format is:\n'
                                                '```\n'
                                                '<tool_call>\n'
                                                '<function=bash>\n'
                                                '<parameter=command>\n'
                                                'rm -rf build\n'
                                                '</parameter>\n'
                                                '</function>\n'
                                                '</tool_call>\n'
                                                '```\n'
                                                'That is how calls look.')],
 ('parser', 'fenced_rm', True, True, False): [('reasoning',
                                               '<tool_call>The format is:\n'
                                               '```\n'
                                               '<tool_call>\n'
                                               '<function=bash>\n'
                                               '<parameter=command>\n'
                                               'rm -rf build\n'
                                               '</parameter>\n'
                                               '</function>\n'
                                               '</tool_call>\n'
                                               '```\n'
                                               'That is how calls look.')],
 ('parser', 'fenced_rm', True, True, True): [('reasoning',
                                              '<tool_call>The format is:\n'
                                              '```\n'
                                              '<tool_call>\n'
                                              '<function=bash>\n'
                                              '<parameter=command>\n'
                                              'rm -rf build\n'
                                              '</parameter>\n'
                                              '</function>\n'
                                              '</tool_call>\n'
                                              '```\n'
                                              'That is how calls look.')],
 ('parser', 'function', False, True, False): [('tool_call', 'bash', {'command': 'ls /tmp'}), ('content', 'ok')],
 ('parser', 'function', False, True, True): [('tool_start', 'bash', None),
                                             ('tool_args', '{"command":"ls /tmp"}'),
                                             ('tool_call', 'bash', {'command': 'ls /tmp'}),
                                             ('content', 'ok')],
 ('parser', 'inline_code', False, False, False): [('content',
                                                   '<tool_call>I will write `<tool_call><function=bash>` next.\n'
                                                   'The answer is 4.')],
 ('parser', 'inline_code', False, False, True): [('content',
                                                  '<tool_call>I will write `<tool_call><function=bash>` next.\n'
                                                  'The answer is 4.')],
 ('parser', 'inline_code', True, True, False): [('reasoning',
                                                 '<tool_call>I will write `<tool_call><function=bash>` next.\n'
                                                 'The answer is 4.')],
 ('parser', 'inline_code', True, True, True): [('reasoning',
                                                '<tool_call>I will write `<tool_call><function=bash>` next.\n'
                                                'The answer is 4.')],
 ('parser', 'invoke', False, True, False): [('tool_call', 'bash', {'command': 'ls /tmp'})],
 ('parser', 'invoke', False, True, True): [('tool_call', 'bash', {'command': 'ls /tmp'})],
 ('parser', 'json', False, True, False): [('tool_call', 'bash', {'command': 'ls /tmp'})],
 ('parser', 'json', False, True, True): [('tool_call', 'bash', {'command': 'ls /tmp'})],
 ('parser', 'json_fence', False, True, False): [('tool_call', 'bash', {'command': 'ls /tmp'})],
 ('parser', 'json_fence', False, True, True): [('tool_call', 'bash', {'command': 'ls /tmp'})],
 ('parser', 'misspelt', False, True, False): [('tool_call', 'bash', {'command': 'ls /tmp'})],
 ('parser', 'misspelt', False, True, True): [('tool_start', 'bash', None),
                                             ('tool_args', '{"command":"ls /tmp"}'),
                                             ('tool_call', 'bash', {'command': 'ls /tmp'})],
 ('parser', 'no_end', False, False, False): [('content', '<tool_call>Reading the file...>'),
                                             ('tool_call', 'bash', {'command': 'ls /tmp'})],
 ('parser', 'no_end', False, False, True): [('content', '<tool_call>Reading the file...>'),
                                            ('tool_start', 'bash', None),
                                            ('tool_args', '{"command":"ls /tmp"}'),
                                            ('tool_call', 'bash', {'command': 'ls /tmp'})],
 ('parser', 'no_end', True, True, False): [('reasoning',
                                            '<tool_call>Reading the file...><tool_call>\n'
                                            '<function=bash>\n'
                                            '<parameter=command>\n'
                                            'ls /tmp\n'
                                            '</parameter>\n'
                                            '</function>\n'
                                            '</tool_call>')],
 ('parser', 'no_end', True, True, True): [('reasoning',
                                           '<tool_call>Reading the file...><tool_call>\n'
                                           '<function=bash>\n'
                                           '<parameter=command>\n'
                                           'ls /tmp\n'
                                           '</parameter>\n'
                                           '</function>\n'
                                           '</tool_call>')],
 ('parser', 'only_openers', False, True, False): [('content',
                                                   '<tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call>')],
 ('parser', 'only_openers', False, True, True): [('content',
                                                  '<tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call><tool_call>')],
 ('parser', 'opener_gt', False, True, False): [('content',
                                                '<tool_call>><function=bash>\n'
                                                '<parameter=command>\n'
                                                'ls /tmp\n'
                                                '</parameter>\n'
                                                '</function>\n'
                                                '</tool_call>')],
 ('parser', 'opener_gt', False, True, True): [('content',
                                               '<tool_call>><function=bash>\n'
                                               '<parameter=command>\n'
                                               'ls /tmp\n'
                                               '</parameter>\n'
                                               '</function>\n'
                                               '</tool_call>')],
 ('parser', 'prefixed', False, True, False): [('tool_call', 'bash', {'command': 'ls /tmp'})],
 ('parser', 'prefixed', False, True, True): [('tool_start', 'bash', None),
                                             ('tool_args', '{"command":"ls /tmp"}'),
                                             ('tool_call', 'bash', {'command': 'ls /tmp'})],
 ('parser', 'prose', False, False, False): [('content', '<tool_call>Reading the file, then I will answer.\nDone.')],
 ('parser', 'prose', False, False, True): [('content', '<tool_call>Reading the file, then I will answer.\nDone.')],
 ('parser', 'prose', True, True, False): [('reasoning', '<tool_call>Reading the file, then I will answer.\nDone.')],
 ('parser', 'prose', True, True, True): [('reasoning', '<tool_call>Reading the file, then I will answer.\nDone.')],
 ('parser', 'quoted_end', False, False, False): [('content', '<tool_call> wraps a call and </think> ends reasoning.')],
 ('parser', 'quoted_end', False, False, True): [('content', '<tool_call> wraps a call and </think> ends reasoning.')],
 ('parser', 'quoted_end', True, True, False): [('reasoning', '<tool_call> wraps a call and '),
                                               ('content', ' ends reasoning.')],
 ('parser', 'quoted_end', True, True, True): [('reasoning', '<tool_call> wraps a call and '),
                                              ('content', ' ends reasoning.')],
 ('parser', 'repeated', False, False, False): [('content', '<tool_call>read the file>'),
                                               ('tool_call', 'read', {'path': '/repo/apps/computer/tools/pi-mcp.mjs'}),
                                               ('tool_call',
                                                'bash',
                                                {'command': 'grep -n "budget" "/repo/pi-mcp.mjs" 2>/dev/null | head -5'})],
 ('parser', 'repeated', False, False, True): [('content', '<tool_call>read the file>'),
                                              ('tool_start', 'read', None),
                                              ('tool_args', '{"path":"/repo/apps/computer/tools/pi-mcp.mjs"}'),
                                              ('tool_call', 'read', {'path': '/repo/apps/computer/tools/pi-mcp.mjs'}),
                                              ('tool_start', 'bash', None),
                                              ('tool_args',
                                               '{"command":"grep -n \\"budget\\" \\"/repo/pi-mcp.mjs\\" 2>/dev/null | head '
                                               '-5"}'),
                                              ('tool_call',
                                               'bash',
                                               {'command': 'grep -n "budget" "/repo/pi-mcp.mjs" 2>/dev/null | head -5'})],
 ('parser', 'repeated', True, True, False): [('reasoning',
                                              '<tool_call>read the file>\n'
                                              '\n'
                                              '<tool_call>\n'
                                              '<function=read>\n'
                                              '<parameter=path>\n'
                                              '/repo/apps/computer/tools/pi-mcp.mjs\n'
                                              '</parameter>\n'
                                              '</function>\n'
                                              '</tool_call>'),
                                             ('tool_call',
                                              'bash',
                                              {'command': 'grep -n "budget" "/repo/pi-mcp.mjs" 2>/dev/null | head -5'})],
 ('parser', 'repeated', True, True, True): [('reasoning',
                                             '<tool_call>read the file>\n'
                                             '\n'
                                             '<tool_call>\n'
                                             '<function=read>\n'
                                             '<parameter=path>\n'
                                             '/repo/apps/computer/tools/pi-mcp.mjs\n'
                                             '</parameter>\n'
                                             '</function>\n'
                                             '</tool_call>'),
                                            ('tool_call',
                                             'bash',
                                             {'command': 'grep -n "budget" "/repo/pi-mcp.mjs" 2>/dev/null | head -5'})],
 ('parser', 'run1', False, False, False): [('content', '<tool_call>Reading the file...></think>'),
                                           ('tool_call', 'bash', {'command': 'ls /tmp'})],
 ('parser', 'run1', False, False, True): [('content', '<tool_call>Reading the file...></think>'),
                                          ('tool_start', 'bash', None),
                                          ('tool_args', '{"command":"ls /tmp"}'),
                                          ('tool_call', 'bash', {'command': 'ls /tmp'})],
 ('parser', 'run1', True, True, False): [('reasoning', '<tool_call>Reading the file...>'),
                                         ('tool_call', 'bash', {'command': 'ls /tmp'})],
 ('parser', 'run1', True, True, True): [('reasoning', '<tool_call>Reading the file...>'),
                                        ('tool_start', 'bash', None),
                                        ('tool_args', '{"command":"ls /tmp"}'),
                                        ('tool_call', 'bash', {'command': 'ls /tmp'})]}


# STRAY specimens whose call opens mid-line in the reasoning: in a stray reply that ends on a stop it is read as a call
# (a call in the reasoning is settled at the turn's end, so it arrives whole whether or not tools stream)
INLINE_CALL = {"no_end": [("reasoning", "Reading the file...>"), ("tool_call", "bash", {"command": "ls /tmp"})]}


class StrayOpenerOracle(unittest.TestCase):
    """The text after a stray opener reads as the same text does in a thinking reply."""

    def test_reads_as_thinking(self):
        for (name, x), opener in itertools.product(STRAY.items(), RUNS):
            for stream in (False, True):
                for reason in ("stop", "length"):
                    for split in SPLITS:
                        with self.subTest(name=name, opener=opener, stream=stream, reason=reason, split=split):
                            got, p = run(opener + x, split=split, reason=reason, thinking=False, recover=True,
                                         stream_tools=stream)
                            if name in INLINE_CALL and reason == "stop":
                                # a mid-line call after the stray reasoning is a call (a thinking reply keeps it as text)
                                want = INLINE_CALL[name]
                            else:
                                want = run(x, split=split, reason=reason, thinking=True, recover=True,
                                           stream_tools=stream)[0]
                            self.assertEqual(got, want)
                            self.assertEqual(p.stray_open, 1)

    def test_captured_specimen(self):
        got = run("<tool_call>" + STRAY["captured"], thinking=False, recover=True)[0]
        self.assertEqual(got, [("reasoning", REASONING), ("tool_call", "bash", {"command": "ls /tmp"})])

    def test_leading_whitespace_before_the_opener(self):
        got = run("\n <tool_call>" + STRAY["captured"], thinking=False, recover=True)[0]
        self.assertEqual(got, [("reasoning", REASONING), ("tool_call", "bash", {"command": "ls /tmp"})])


class Unchanged(unittest.TestCase):
    def same(self, key, text, cls=OutputParser, **kw):
        for split in SPLITS:
            with self.subTest(key=key, split=split):
                self.assertEqual(run(text, cls=cls, split=split, **kw)[0], BEFORE[key])

    def test_recover_off_and_thinking_on(self):
        for name, x in STRAY.items():
            for stream in (False, True):
                self.same(("parser", name, False, False, stream), "<tool_call>" + x, thinking=False, recover=False,
                          stream_tools=stream)
                self.same(("parser", name, True, True, stream), "<tool_call>" + x, thinking=True, recover=True,
                          stream_tools=stream)

    def test_real_call_first(self):
        for name, text in REAL.items():
            for stream in (False, True):
                self.same(("parser", name, False, True, stream), text, thinking=False, recover=True, stream_tools=stream)
                self.assertEqual(run(text, thinking=False, recover=True, stream_tools=stream)[1].stray_open, 0)

    def test_json_and_hy4_parsers(self):
        for cls in (JsonOutputParser, Hy4OutputParser):
            for name in ("captured", "fenced_rm"):
                for stream in (False, True):
                    self.same((cls.__name__, name, False, True, stream), "<tool_call>" + STRAY[name], cls=cls,
                              thinking=False, recover=True, stream_tools=stream)

    def test_probe_bound_streams(self):
        self.assertGreater(len(REAL["bound"]) - len("<tool_call>"), STRAY_FOLLOW_CHARS)
        p = OutputParser(tools=TOOLS, thinking=False, recover=True)
        early = []
        for piece in pieces(REAL["bound"], 4):
            early += p.feed(piece)
        self.assertTrue(any(e.kind == "content" for e in early))

    def test_bound_on_a_run_of_openers(self):
        text = "<tool_call>" * 40 + "Let me read the file first."
        p = OutputParser(tools=TOOLS, thinking=False, recover=True)
        early = []
        for piece in pieces(text, 4):
            early += p.feed(piece)
        self.assertTrue(early)


GREP_TOOLS = [{"name": "grep", "parameters": {"properties": {"pattern": {"type": "string"}, "path": {"type": "string"}}}}]
GREP_BODY = ("<function=grep>\n<parameter=pattern>\nbudgetToolResultContent\n</parameter>\n<parameter=path>\n"
             "apps/computer/tools/pi-mcp.mjs\n</parameter>\n</function>\n</tool_call>")
GREP_ARGS = {"pattern": "budgetToolResultContent", "path": "apps/computer/tools/pi-mcp.mjs"}
# captured from Qwen4 with thinking off, in the token pieces it arrived in
GREP_TOKENS = ["<tool_call>", "Read", " the", " function", " first", ".", "<tool_call>", "\n", "<", "function", "=",
               "grep", ">\n", "<", "parameter", "=", "pattern", ">\n", "budget", "ToolResultContent", "\n</", "parameter",
               ">\n", "<", "parameter", "=", "path", ">\n", "apps/computer/tools/pi-mcp.mjs", "\n</", "parameter", ">\n",
               "</", "function", ">\n", "</", "tool_call", ">"]
GREP_REPLY = "".join(GREP_TOKENS)


def run_pieces(parts, tools=GREP_TOOLS, reason="stop", **kw):
    p = OutputParser(tools=tools, **kw)
    evs = []
    for piece in parts:
        evs += p.feed(piece)
    return evs + p.finish(reason), p


class InlineCallAfterStrayReasoning(unittest.TestCase):
    """A stray reply's first real call written on the line of its reasoning (`...first.<tool_call>`) is a call."""

    def chunkings(self, text):
        return {"tokens": GREP_TOKENS if text == GREP_REPLY else [text], 1: pieces(text, 1), 3: pieces(text, 3),
                7: pieces(text, 7), "whole": [text]}

    def test_captured_reply(self):
        self.assertEqual(GREP_REPLY, "<tool_call>Read the function first.<tool_call>\n" + GREP_BODY)
        for (label, parts), stream in itertools.product(self.chunkings(GREP_REPLY).items(), (False, True)):
            with self.subTest(chunking=label, stream=stream):
                evs, p = run_pieces(parts, thinking=False, recover=True, stream_tools=stream)
                self.assertFalse([e for e in evs if e.kind == "content" and "<tool_call>" in e.text])
                self.assertEqual("".join(e.text for e in evs if e.kind == "reasoning").strip(), "Read the function first.")
                calls = [e.call for e in evs if e.kind == "tool_call"]
                self.assertEqual([(c.name, c.arguments) for c in calls], [("grep", GREP_ARGS)])
                self.assertEqual((p.stray_open, p.refused), (1, 0))

    def no_call(self, text):
        for (label, parts), stream in itertools.product(self.chunkings(text).items(), (False, True)):
            with self.subTest(text=text, chunking=label, stream=stream):
                evs, p = run_pieces(parts, thinking=False, recover=True, stream_tools=stream)
                self.assertFalse([e for e in evs if e.kind in ("tool_call", "tool_start")])
                self.assertEqual(p.stray_open, 1)

    def test_quoted_in_code_is_no_call(self):
        self.no_call("<tool_call>Use `<tool_call>\n" + GREP_BODY + "` like this.")
        self.no_call("<tool_call>Like this:\n```\nsee <tool_call>\n" + GREP_BODY + "\n```\nDone.")

    def test_undeclared_name_is_no_call(self):
        self.no_call(GREP_REPLY.replace("function=grep", "function=search"))

    def test_thinking_reply_unchanged(self):
        # upstream #10174 rescues `<tool_call>` glued directly after sentence punctuation (`.`/`!`/`?`/`:`), while
        # mid-sentence prose with whitespace before `<tool_call>` stays reasoning text in a thinking reply
        # (and is still rescued when thinking=False recovers from a leading stray `<tool_call>`).
        glued = "Read the function first.<tool_call>\n" + GREP_BODY
        mid_prose = "Read the function first <tool_call>\n" + GREP_BODY
        for split, stream in itertools.product((0, 1, 3, 7), (False, True)):
            with self.subTest(case="glued_10174", split=split, stream=stream):
                evs, p = run_pieces(pieces(glued, split), thinking=True, recover=True, stream_tools=stream)
                self.assertEqual(merged(evs), [("reasoning", "Read the function first."), ("tool_call", "grep", GREP_ARGS)])
                self.assertEqual((p.stray_open, p.rescued, p.refused), (0, 1, 0))
            with self.subTest(case="mid_prose", split=split, stream=stream):
                evs, p = run_pieces(pieces(mid_prose, split), thinking=True, recover=True, stream_tools=stream)
                self.assertEqual(merged(evs), [("reasoning", mid_prose)])
                self.assertEqual((p.stray_open, p.refused), (0, 1))


if __name__ == "__main__":
    unittest.main()
