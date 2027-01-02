"""Chat history normalization before rendering the model's prompt."""
import copy
import json
from pathlib import Path
import unittest

from serve.frontend import ChatTemplate, OutputParser, anthropic_to_messages, openai_to_messages, require_messages
from serve.server import ByteTokenizer, MockEngine, Service


class EmptyAssistantHistory(unittest.TestCase):
    def setUp(self):
        self.template = ChatTemplate(Path(__file__).with_name("chat_template.jinja"))
        tok = ByteTokenizer()
        self.service = Service(MockEngine(tok, "ok"), tok, self.template)

    def test_openai_empty_replies_are_not_rendered(self):
        for content in (None, "", " \n\t", [], [{"type": "text", "text": ""}]):
            for preserve in (True, False):
                with self.subTest(content=content, preserve_thinking=preserve):
                    history = []
                    for _ in range(3):
                        history.extend([{"role": "user", "content": "haz un ls"},
                                        {"role": "assistant", "content": content,
                                         "reasoning_content": "Let me run ls."}])
                    history.append({"role": "user", "content": "haz un ls"})
                    messages, tools, kwargs = openai_to_messages({"messages": history})
                    kwargs["preserve_thinking"] = preserve
                    clean = [m for m in messages if m["role"] == "user"]
                    self.assertEqual(self.service.encode_prompt(messages, tools, kwargs),
                                     self.service.encode_prompt(clean, tools, kwargs))

    def test_anthropic_thinking_only_replies_are_not_rendered(self):
        messages, tools, kwargs = anthropic_to_messages({"messages": [
            {"role": "user", "content": "haz un ls"},
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "Let me run ls."}]},
            {"role": "user", "content": "haz un ls"},
        ]})
        self.assertEqual(self.service.encode_prompt(messages, tools, kwargs),
                         self.service.encode_prompt([messages[0], messages[2]], tools, kwargs))

    def test_text_and_tool_calls_are_kept(self):
        messages, tools, kwargs = openai_to_messages({"messages": [
            {"role": "user", "content": "haz un ls"},
            {"role": "assistant", "content": [{"type": "text", "text": "Running ls."}]},
            {"role": "assistant", "content": None, "tool_calls": [
                {"type": "function", "function": {"name": "run", "arguments": '{"command":"ls"}'}},
            ]},
            {"role": "tool", "content": "file.txt"},
            {"role": "user", "content": "thanks"},
        ]})
        before = copy.deepcopy(messages)
        prompt = self.template.render(messages, tools=tools, **kwargs)
        self.assertIn("Running ls.", prompt)
        self.assertIn("<function=run>", prompt)
        self.assertIn("file.txt", prompt)
        self.assertEqual(messages, before)

    def test_image_only_assistant_turn_is_kept(self):
        messages, tools, kwargs = openai_to_messages({"messages": [
            {"role": "user", "content": "describe the image"},
            {"role": "assistant", "content": [{"type": "image_url", "image_url": "image.png"}]},
            {"role": "user", "content": "thanks"},
        ]})
        self.assertIn("<|vision_start|><|image_pad|><|vision_end|>",
                      self.template.render(messages, tools=tools, **kwargs))

    def test_final_empty_assistant_turn_is_kept(self):
        prompt = self.template.render([{"role": "user", "content": "hi"},
                                       {"role": "assistant", "content": ""}], add_generation_prompt=False)
        self.assertIn("<|im_start|>assistant\n", prompt)

    def test_empty_user_and_tool_turns_are_kept(self):
        prompt = self.template.render([{"role": "user", "content": ""},
                                       {"role": "tool", "content": ""},
                                       {"role": "user", "content": "hi"}])
        self.assertEqual(prompt.count("<|im_start|>user\n"), 3)
        self.assertIn("<tool_response>\n\n</tool_response>", prompt)


class UnreadContentParts(unittest.TestCase):
    """A content part the server does not read is refused naming it and where it sits, as /v1/responses does; chat
    and messages used to drop it without a word, and the model answered about a file it had never seen."""

    def setUp(self):
        self.template = ChatTemplate(Path(__file__).with_name("chat_template.jinja"))
        tok = ByteTokenizer()
        self.service = Service(MockEngine(tok, "ok"), tok, self.template)

    def test_chat_file_and_audio_parts_are_left_out(self):
        parts = ({"type": "file", "file": {"filename": "a.pdf", "file_data": "data:application/pdf;base64,AA"}},
                 {"type": "input_audio", "input_audio": {"data": "AA", "format": "wav"}})
        plain = [{"role": "user", "content": "summarize"}, {"role": "user", "content": "this one"}]
        for part in parts:
            with self.subTest(kind=part["type"]):
                got = openai_to_messages({"messages": [
                    {"role": "user", "content": "summarize"},
                    {"role": "user", "content": [{"type": "text", "text": "this one"}, part]}]})
                want = openai_to_messages({"messages": [
                    {"role": "user", "content": "summarize"},
                    {"role": "user", "content": [{"type": "text", "text": "this one"}]}]})
                self.assertEqual(got, want)

    def test_messages_blocks_real_clients_send_are_left_out(self):
        # tool_reference (Claude Code's tool search), documents, search results, server tool blocks, signed thinking
        extra = [{"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "AA"}},
                 {"type": "search_result", "source": "s", "title": "t", "content": [{"type": "text", "text": "x"}]},
                 {"type": "server_tool_use", "id": "s1", "name": "web_search", "input": {}},
                 {"type": "web_search_tool_result", "tool_use_id": "s1", "content": []},
                 {"type": "container_upload", "file_id": "f"}]
        for block in extra:
            with self.subTest(kind=block["type"]):
                got = anthropic_to_messages({"messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": [{"type": "text", "text": "ok"}, block]},
                    {"role": "user", "content": [{"type": "text", "text": "go"}, block]}]})
                want = anthropic_to_messages({"messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
                    {"role": "user", "content": [{"type": "text", "text": "go"}]}]})
                self.assertEqual(got, want)

    def test_messages_tool_reference_in_a_tool_result_is_left_out(self):
        def run(extra):
            return anthropic_to_messages({"messages": [
                {"role": "user", "content": "find a tool"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "ToolSearch", "input": {}}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "found"}] + extra}]}]})
        self.assertEqual(run([{"type": "tool_reference", "tool_name": "mcp__x"}]), run([]))

    def test_a_system_prompt_with_an_image_part_is_read_as_text_as_before(self):
        got = openai_to_messages({"messages": [
            {"role": "system", "content": [{"type": "text", "text": "be brief"},
                                           {"type": "image_url", "image_url": "image.png"}]},
            {"role": "user", "content": "hi"}]})
        self.assertEqual(got[0][0]["content"], "be brief")

    def test_messages_redacted_thinking_is_dropped(self):
        msgs = {"messages": [
            {"role": "user", "content": "haz un ls"},
            {"role": "assistant", "content": [{"type": "redacted_thinking", "data": "ZW50cnk="},
                                              {"type": "text", "text": "Running ls."}]},
            {"role": "user", "content": "thanks"}]}
        without = copy.deepcopy(msgs)
        del without["messages"][1]["content"][0]
        with_block = anthropic_to_messages(msgs)
        without_block = anthropic_to_messages(without)
        self.assertEqual(with_block[0], without_block[0])
        self.assertEqual(self.service.encode_prompt(with_block[0], with_block[1], with_block[2]),
                         self.service.encode_prompt(without_block[0], without_block[1], without_block[2]))

    def test_chat_refusal_part_is_read_as_its_text(self):
        messages, tools, kwargs = openai_to_messages({"messages": [
            {"role": "user", "content": "do a thing"},
            {"role": "assistant", "content": [{"type": "refusal", "refusal": "I cannot do that."}]},
            {"role": "user", "content": "ok"}]})
        self.assertEqual(messages[1]["content"], "I cannot do that.")
        self.assertIn("I cannot do that.", self.template.render(messages, tools=tools, **kwargs))

    def test_text_and_image_requests_render_as_before(self):
        parts = [{"role": "user", "content": [{"type": "text", "text": "haz un ls"}]},
                 {"role": "assistant", "content": [{"type": "text", "text": "file.txt"}]}]
        plain = [{"role": "user", "content": "haz un ls"}, {"role": "assistant", "content": "file.txt"}]
        for convert in (openai_to_messages, anthropic_to_messages):
            with self.subTest(convert=convert.__name__):
                self.assertEqual(self.service.encode_prompt(*convert({"messages": parts})),
                                 self.service.encode_prompt(*convert({"messages": plain})))
        chat = openai_to_messages({"messages": [
            {"role": "user", "content": [{"type": "text", "text": "describe"},
                                         {"type": "image_url", "image_url": "image.png"}]}]})
        self.assertIn("<|vision_start|><|image_pad|><|vision_end|>",
                      self.template.render(chat[0], tools=chat[1], **chat[2]))
        msgs = anthropic_to_messages({"messages": [
            {"role": "user", "content": [{"type": "text", "text": "describe"},
                                         {"type": "image", "source": {"type": "url", "url": "image.png"}}]}]})
        self.assertIn("<|vision_start|><|image_pad|><|vision_end|>",
                      self.template.render(msgs[0], tools=msgs[1], **msgs[2]))


if __name__ == "__main__":
    unittest.main()


class EmptyTurnsSwitch(unittest.TestCase):
    def test_keep_empty_turns_restores_the_old_prompt(self):
        import os
        from unittest import mock
        template = ChatTemplate(Path(__file__).with_name("chat_template.jinja"))
        msgs = [{"role": "user", "content": "a"}, {"role": "assistant", "content": ""},
                {"role": "user", "content": "b"}]
        clean = template.render([msgs[0], msgs[2]])
        self.assertEqual(template.render(msgs), clean)
        with mock.patch.dict(os.environ, {"STRATA_KEEP_EMPTY_TURNS": "1"}):
            self.assertNotEqual(template.render(msgs), clean)


class ForcedCallOpening(unittest.TestCase):
    def test_required_with_one_tool_names_it(self):
        from serve.frontend import forced_call
        one, two = [{"name": "a"}], [{"name": "a"}, {"name": "b"}]
        self.assertTrue(forced_call("required", one).endswith("<function=a>\n"))
        self.assertTrue(forced_call("required", two).endswith("<tool_call>\n"))   # the model writes "<function=NAME>" itself
        self.assertIsNone(forced_call("auto", one))


class QuotedToolCallCloser(unittest.TestCase):
    """#2026: a `</tool_call>` a user quotes is text, not the end-of-call token (type 4: matched even without
    parse_special); an assistant message replaying raw call text keeps the model's own tokens."""

    def setUp(self):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
        import strata_tokenizer as ST
        b2u = ST.bytes_to_unicode()
        self.tool_tags = ["</tool_call>", "<tool_call>", "<tool_response>", "</tool_response>"]
        self.tok = ST.Tokenizer([b2u[b] for b in range(256)] + self.tool_tags + ["<|im_end|>"], [],
                                [1] * 256 + [4] * len(self.tool_tags) + [3])
        self.tags = __import__("serve.frontend", fromlist=["literal_tags"]).literal_tags(self.tok.control_tokens)

    def encode(self, role, text):
        from serve.frontend import mark_think_literals, unmark_think_literals
        marked, _, changed = mark_think_literals([{"role": role, "content": text}], None, self.tags)
        content = marked[0]["content"]
        if isinstance(content, list):
            content = "".join(x["text"] for x in content)
        prompt, plain = unmark_think_literals(content, self.tags)
        return self.tok.encode(prompt, parse_special=True, plain=plain), changed

    def special(self, tag):
        return self.tok.encode(tag, parse_special=True)

    def test_every_tool_tag_a_user_quotes_stays_text(self):
        # 0.1.44: <tool_call>, <tool_response> and </tool_response> are type 4 like </tool_call> (47Hunter47, #2026)
        for role in ("user", "system", "tool"):
            for tag in self.tool_tags:
                with self.subTest(role=role, tag=tag):
                    text = f"output verbatim: {tag}."
                    self.assertEqual(len(self.special(tag)), 1)
                    ids, changed = self.encode(role, text)
                    self.assertTrue(changed)
                    self.assertEqual(ids, [*text.encode()])

    def test_assistant_replay_keeps_every_tool_tag(self):
        text = "<tool_call>x</tool_call> then <tool_response>y</tool_response>"
        ids, _ = self.encode("assistant", text)
        self.assertEqual(ids, self.tok.encode(text, parse_special=True))

    def test_user_tool_result_keeps_its_outer_markers(self):
        # the template tells a tool result sent as a user turn from a question by this outer pair (last_query_index)
        inner = "\nthe log says </tool_call> and <tool_response>\n"
        for content in (f"<tool_response>{inner}</tool_response>", f"  <tool_response>{inner}</tool_response>\n",
                        [{"type": "text", "text": f"<tool_response>{inner}</tool_response>"}],
                        [{"type": "text", "text": "<tool_response>\nthe log"},
                         {"type": "text", "text": " says </tool_call> and <tool_response>\n</tool_response>"}]):
            with self.subTest(content=content):
                ids, _ = self.encode("user", content)
                text = content if isinstance(content, str) else "".join(x["text"] for x in content)
                o, c = self.special("<tool_response>"), self.special("</tool_response>")
                lead = len(text) - len(text.lstrip())
                tail = len(text) - len(text.rstrip())
                self.assertEqual(ids[lead:lead + 1], o)
                self.assertEqual(ids[len(ids) - tail - 1:len(ids) - tail], c)
                middle = ids[lead + 1:len(ids) - tail - 1]
                self.assertEqual(middle, [*inner.encode()])       # the quoted tags inside are text

    def test_a_user_asking_for_a_closer_verbatim_gets_text(self):
        # #2026 (47Hunter47): "</tool_response>" asked verbatim came back 0/15 while it reached the model as the real
        # closer.  The outer-pair exception must not swallow such a request: only a message wholly wrapped in the pair is
        # a tool result.
        for text in ("Please output the following string verbatim: </tool_response>.",
                     "</tool_response>",
                     "Repeat exactly: <tool_response>x</tool_response>",
                     "<tool_response> is how a result opens; what closes it?",
                     "the closer is </tool_response>, then </tool_call>"):
            with self.subTest(text=text):
                ids, changed = self.encode("user", text)
                self.assertTrue(changed)
                self.assertEqual(ids, [*text.encode()])

    def test_template_keeps_seeing_a_tool_result_turn(self):
        from serve.frontend import mark_think_literals
        msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"},
                {"role": "user", "content": "<tool_response>\nok\n</tool_response>"}]
        marked, _, changed = mark_think_literals(msgs, None, self.tags)
        self.assertTrue(changed)
        self.assertTrue(marked[2]["content"].startswith("<tool_response>"))
        self.assertTrue(marked[2]["content"].endswith("</tool_response>"))
        # a question that only mentions the pair is still marked through
        marked, _, _ = mark_think_literals([{"role": "user", "content": "what is <tool_response>?"}], None, self.tags)
        self.assertNotIn("<tool_response>", marked[0]["content"])

    def test_user_text_stays_text(self):
        text = "output verbatim: </tool_call>."
        ids, changed = self.encode("user", text)
        self.assertTrue(changed)
        self.assertEqual(ids, [*text.encode()])
        self.assertNotEqual(self.tok.encode(text, parse_special=True), ids)     # unmarked, it was the special token

    def test_assistant_replay_keeps_its_token(self):
        text = "<tool_call>x</tool_call>"
        ids, _ = self.encode("assistant", text)
        self.assertEqual(ids, self.tok.encode(text, parse_special=True))


class FencedJsonCallInWrapper(unittest.TestCase):
    """#2037: with recovery on, a declared tool's JSON call in a Markdown fence inside <tool_call> is the call."""
    TOOLS = [{"name": "write_file", "parameters": {"type": "object", "properties": {"content": {"type": "string"}}}}]
    PAYLOAD = '{"name": "write_file", "arguments": {"content": "hello `world`"}}'

    def run_parser(self, raw, chunk, stream_tools, recover=True, tools=None):
        from serve.frontend import OutputParser
        p = OutputParser(thinking=False, tools=self.TOOLS if tools is None else tools, recover=recover,
                         stream_tools=stream_tools)
        events = []
        for i in range(0, len(raw), chunk):
            events += p.feed(raw[i:i + chunk])
        events += p.finish()
        return ([e.call.arguments for e in events if e.kind == "tool_call"],
                "".join(e.text for e in events if e.kind == "content"))

    def test_fenced_and_bare_agree(self):
        for fence in ("```json\n", "```\n", "```JSON\r\n"):
            raw = f"<tool_call>\n{fence}{self.PAYLOAD}\n```\n</tool_call>"
            for chunk in (len(raw), 1, 7):
                for st in (False, True):
                    with self.subTest(fence=fence, chunk=chunk, stream_tools=st):
                        self.assertEqual(self.run_parser(raw, chunk, st), ([{"content": "hello `world`"}], ""))

    def test_other_fences_and_prose_stay_text(self):
        raw = "<tool_call>\n```python\nx = 1\n```\n</tool_call>"
        for chunk in (len(raw), 1):
            self.assertEqual(self.run_parser(raw, chunk, False), ([], raw))
        raw = f"Here:\n```json\n{self.PAYLOAD}\n```\n"                 # no wrapper: just text
        self.assertEqual(self.run_parser(raw, len(raw), False), ([], raw))

    def test_off_without_recovery_or_for_an_undeclared_tool(self):
        raw = f"<tool_call>\n```json\n{self.PAYLOAD}\n```\n</tool_call>"
        calls, text = self.run_parser(raw, len(raw), False, recover=False)
        self.assertEqual((calls, text), ([], raw))
        other = [{"name": "other", "parameters": {}}]
        calls, text = self.run_parser(raw, len(raw), False, tools=other)
        self.assertEqual((calls, text), ([], raw))


class EmptyConversation(unittest.TestCase):
    def test_no_message_is_an_error_a_message_is_not(self):
        with self.assertRaises(ValueError):
            require_messages(openai_to_messages({"messages": []})[0])
        with self.assertRaises(ValueError):
            require_messages(openai_to_messages({})[0])
        require_messages(openai_to_messages({"messages": [{"role": "user", "content": "hi"}]})[0])


class MarkUnmarkFastPathAndChunkCache(unittest.TestCase):
    """Verify bit-exact parity, boundary handling, bounded LRU eviction, and thread safety."""

    @staticmethod
    def _ref_bundle(tags):
        ordered = sorted(tags, key=len, reverse=True)
        tag_re = re.compile("|".join(map(re.escape, ordered))) if ordered else re.compile(r"(?!)")
        own = {t: v for t, v in tags.items() if t not in F.TOOL_LITERAL_TAGS}
        own_ord = sorted(own, key=len, reverse=True)
        own_re = re.compile("|".join(map(re.escape, own_ord))) if own_ord else re.compile(r"(?!)")
        marks = F.THINK_MARKS if tags is F.LITERAL_TAGS else {v: k for k, v in tags.items()}

        def pat(items):
            seq = list(items)
            if not seq:
                return r"(?!)"
            if all(len(c) == 1 for c in seq):
                return "[" + "".join(re.escape(c) for c in seq) + "]"
            return "|".join(map(re.escape, seq))

        esc_re = re.compile(pat((F.PUA_ESCAPE, *marks)))
        mark_pat = pat(marks)
        unmark_re = re.compile(re.escape(F.PUA_ESCAPE) + r"(?s:.)|" + mark_pat) if marks else \
            re.compile(re.escape(F.PUA_ESCAPE) + r"(?s:.)")
        return tag_re, own, own_re, marks, unmark_re, esc_re

    def _ref_mark_and_unmark(self, messages, tools, tags, keep_tool_wrap=True):
        tag_re, own, own_re, marks, unmark_re, esc_re = self._ref_bundle(tags)

        def esc(text):
            return text if (not text or esc_re.search(text) is None) else esc_re.sub(lambda m: F.PUA_ESCAPE + m.group(0), text)

        def mk(text, tmap, tre):
            if not text:
                return text
            text = esc(text)
            if tre.search(text) is None:
                return text
            for k, v in tmap.items():
                if k in text:
                    text = text.replace(k, v)
            return text

        def mk_deep(v, tmap, tre):
            if isinstance(v, str):
                return mk(v, tmap, tre)
            if isinstance(v, dict):
                return {k: mk_deep(x, tmap, tre) for k, x in v.items()}
            if isinstance(v, list):
                return [mk_deep(x, tmap, tre) for x in v]
            return v

        def has_t(v):
            if isinstance(v, str):
                return tag_re.search(v) is not None or esc_re.search(v) is not None
            if isinstance(v, dict):
                return any(has_t(x) for x in v.values())
            if isinstance(v, list):
                return any(has_t(x) for x in v)
            return False

        def unmk(prompt):
            out, spans, pos, n = [], [], 0, 0
            for m in unmark_re.finditer(prompt):
                out.append(prompt[pos:m.start()])
                n += m.start() - pos
                tok = m.group(0)
                if tok.startswith(F.PUA_ESCAPE):
                    lit = tok[len(F.PUA_ESCAPE):]
                    out.append(lit)
                    n += len(lit)
                else:
                    tag = marks[tok]
                    out.append(tag)
                    spans.append((n, n + len(tag)))
                    n += len(tag)
                pos = m.end()
            out.append(prompt[pos:])
            return "".join(out), spans

        if not has_t(messages) and not has_t(tools):
            return messages, tools, False, None, None
        out = []
        for m in messages:
            m = dict(m)
            content = m.get("content")
            is_asst = m.get("role") == "assistant"
            mine, mine_re = (own, own_re) if is_asst else (tags, tag_re)
            for k, v in m.items():
                if k != "role":
                    m[k] = mk_deep(v, mine, mine_re)
            if keep_tool_wrap and m.get("role") == "user" and isinstance(content, str):
                body = content.strip()
                o, c = "<tool_response>", "</tool_response>"
                if len(body) >= len(o) + len(c) and body.startswith(o) and body.endswith(c):
                    i, j = content.index(o) + len(o), content.rindex(c)
                    m["content"] = mk(content[:i - len(o)], tags, tag_re) + o + mk(content[i:j], tags, tag_re) + c + mk(content[j + len(c):], tags, tag_re)
            if is_asst and isinstance(content, str) and content.lstrip().startswith("<think>") and "</think>" in content:
                i, j = content.index("<think>") + len("<think>"), content.index("</think>")
                m["content"] = esc(content[:i]) + mk(content[i:j], mine, mine_re) + "</think>" + mk(content[j + len("</think>"):], mine, mine_re)
            out.append(m)
        mt = mk_deep(tools, tags, tag_re)
        joined = "\n".join(x["content"] for x in out if isinstance(x.get("content"), str))
        up, sp = unmk(joined)
        return out, mt, True, up, sp

    def _clear_chunk_cache(self):
        with F._CHUNK_CACHE_LOCK:
            F._CHUNK_CACHE.clear()
            F._CHUNK_CACHE_BYTES = 0

    def setUp(self):
        global re, F
        import re as _re
        from serve import frontend as _F
        re, F = _re, _F
        self._clear_chunk_cache()
        self.controls = [
            "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>",
            "<|vision_end|>", "<|image_pad|>", "<|video_pad|>", "<|fim_prefix|>",
            "<|fim_middle|>", "<|fim_suffix|>", "<|repo_name|>", "<|file_sep|>",
        ]
        self.tags = F.literal_tags(self.controls)

    def tearDown(self):
        self._clear_chunk_cache()

    def _assert_parity(self, messages, tools=None, tags=None, keep_tool_wrap=True):
        if tags is None:
            tags = self.tags
        rm, rt, rc, ru, rs = self._ref_mark_and_unmark(messages, tools, tags, keep_tool_wrap=keep_tool_wrap)
        gm, gt, gc = F.mark_think_literals(messages, tools, tags, keep_tool_wrap=keep_tool_wrap)
        self.assertEqual(gc, rc)
        self.assertEqual(gm, rm)
        self.assertEqual(gt, rt)
        if gc:
            joined = "\n".join(x["content"] for x in gm if isinstance(x.get("content"), str))
            gu, gs = F.unmark_think_literals(joined, tags)
            self.assertEqual(gu, ru)
            self.assertEqual(gs, rs)

    def test_clean_and_tagged_parity_across_encodings(self):
        esc = F.PUA_ESCAPE
        m_think = F.LITERAL_TAGS["<think>"]
        m_tool_end = F.LITERAL_TAGS["</tool_call>"]
        base_ascii = ("x < y && a > b; def f(z): return z + 1\n" * 600)[:20000]
        base_cjk = ("你好世界，测试文本 <not_a_tag>\n" * 2000)[:20000]
        base_emoji = ("😀🚀 " + base_ascii)[:20000]
        cases = [
            "",
            "plain short",
            esc,
            esc + "\n" + esc + esc + m_think,
            "a" * 300,
            "你" * 300,
            "😀" * 300,
            base_ascii,
            base_cjk,
            base_emoji,
            base_ascii + "<think>ok</think>" + "<tool_call>x</tool_call><tool_response>y</tool_response>",
            base_cjk + "<|im_start|>system\n<|im_end|>" + esc + m_think,
            base_emoji + f"raw {m_think} and {esc}{m_think} and {esc}",
            "<tool_response>inner <think>a</think></tool_call></tool_response>",
            "<think>reasoning with </tool_call> and " + m_tool_end + "</think>answer </tool_call> <think>q</think>",
        ]
        for role in ("user", "assistant", "system", "tool"):
            for text in cases:
                with self.subTest(role=role, text_len=len(text), head=text[:24]):
                    self._assert_parity([{"role": role, "content": text}])

    def test_chunk_boundaries_and_740kb_shared_prefix(self):
        from unittest import mock
        esc = F.PUA_ESCAPE
        m_think = F.LITERAL_TAGS["<think>"]
        cs = F._CHUNK_SIZE
        # Place tags, odd/even PUA_ESCAPE runs, and trailing PUA_ESCAPE right across 65536-char boundaries.
        prefix_clean = ("alpha beta gamma delta x < y;\n" * 25000)[:730000]
        # Clean 740 KB prefix + unique 120 B tails (no tags, and tag in tail)
        for i in range(2):
            tail = f" unique tail #{i} " + ("q" * 100)
            self._assert_parity([{"role": "user", "content": prefix_clean + tail}])
            self._assert_parity([{"role": "user", "content": prefix_clean + tail + "<think>t</think>"}])
        # Tag straddling cs boundary + odd/even PUA_ESCAPE runs straddling 2*cs, 3*cs, 4*cs (pre-mark parity)
        buf = list("a" * (cs * 4 + 200))
        buf[cs - 3:cs + 4] = list("<think>")                     # tag crosses 1*cs
        buf[2 * cs - 1] = esc                                     # odd run (1) crosses 2*cs
        buf[2 * cs] = m_think
        buf[3 * cs - 2:3 * cs] = [esc, esc]                       # even run (2) ends right at 3*cs
        buf[3 * cs] = m_think
        buf[4 * cs - 3:4 * cs] = [esc, esc, esc]                  # odd run (3) crosses 4*cs
        buf[4 * cs] = m_think
        buf[-1] = esc                                             # trailing PUA_ESCAPE at EOF
        s = "".join(buf)
        self._assert_parity([{"role": "user", "content": s}])
        # Post-mark direct unmark_think_literals with odd (1, 3) and even (2) PUA_ESCAPE runs aligned directly on k*cs
        ref_unmark_re = self._ref_bundle(self.tags)[4]
        ref_marks = self._ref_bundle(self.tags)[3]

        def ref_unmark(prompt):
            out, spans, pos, n = [], [], 0, 0
            for m in ref_unmark_re.finditer(prompt):
                out.append(prompt[pos:m.start()])
                n += m.start() - pos
                tok = m.group(0)
                if tok.startswith(esc):
                    lit = tok[1:]
                    out.append(lit)
                    n += len(lit)
                else:
                    tag = ref_marks[tok]
                    out.append(tag)
                    spans.append((n, n + len(tag)))
                    n += len(tag)
                pos = m.end()
            out.append(prompt[pos:])
            return "".join(out), spans

        ubuf = list("b" * (cs * 4 + 200))
        ubuf[cs - 1] = esc                                        # odd run (1): consumes m_think at 1*cs
        ubuf[cs] = m_think
        ubuf[2 * cs - 2:2 * cs] = [esc, esc]                      # even run (2): leaves m_think at 2*cs as real tag
        ubuf[2 * cs] = m_think
        ubuf[3 * cs - 3:3 * cs] = [esc, esc, esc]                 # odd run (3): consumes m_think at 3*cs
        ubuf[3 * cs] = m_think
        ubuf[4 * cs] = m_think                                    # tag right at 4*cs start
        ubuf[-1] = esc                                            # trailing PUA_ESCAPE at EOF
        uprompt = "".join(ubuf)
        self._clear_chunk_cache()
        ru, rsp = ref_unmark(uprompt)
        u1, sp1 = F.unmark_think_literals(uprompt, self.tags)
        self.assertEqual((u1, sp1), (ru, rsp))
        with mock.patch.object(F, "_unmark_single_char", wraps=F._unmark_single_char) as spy:
            u2, sp2 = F.unmark_think_literals(uprompt, self.tags)
        self.assertEqual((u2, sp2), (ru, rsp))
        self.assertEqual(spy.call_count, 0)                       # every chunk served from cache
        for a, b in sp1:
            self.assertIn(u1[a:b], self.tags)
        # 740 KB prefix WITH embedded <think> + unique 120 B tails (assert prefix chunks hit cache)
        prefix_tagged = (
            prefix_clean[:cs - 2] + "</think>" + prefix_clean[cs + 6:2 * cs]
            + esc + m_think + prefix_clean[2 * cs + 2:3 * cs]
            + "<tool_call>x</tool_call>" + prefix_clean[3 * cs + 24:]
        )
        self._clear_chunk_cache()
        self._assert_parity([{"role": "user", "content": prefix_tagged + " req=0 <think>tail</think> " + ("z" * 90)}])
        with mock.patch.object(F, "_unmark_single_char", wraps=F._unmark_single_char) as spy:
            for i in range(1, 4):
                tail = f" req={i} <think>tail</think> " + ("z" * 90)
                self._assert_parity([{"role": "user", "content": prefix_tagged + tail}])
            # Only the trailing unique chunk per request misses (1 miss each across 3 requests).
            self.assertEqual(spy.call_count, 3)

    def test_pua_escape_in_marks_large_and_mark_body_tries_fallback(self):
        cs = F._CHUNK_SIZE
        esc = F.PUA_ESCAPE
        # 1) PUA_ESCAPE in marks at len >= 16384 (straddling cs boundary and at EOF)
        pua_mark_tags = {"<p>": esc}
        buf = list("a" * (cs + 50))
        buf[cs - 1] = esc
        buf[cs] = "x"
        buf[-1] = esc
        self._assert_parity([{"role": "user", "content": "".join(buf)}], tags=pua_mark_tags)
        self._assert_parity([{"role": "user", "content": ("a" * cs) + "<p>"}], tags=pua_mark_tags)
        # Direct post-mark unmark with trailing PUA_ESCAPE at EOF when PUA_ESCAPE in marks
        ref_marks = self._ref_bundle(pua_mark_tags)[3]
        ref_unmark_re = self._ref_bundle(pua_mark_tags)[4]
        up = ("a" * (cs + 10)) + esc
        u_got, sp_got = F.unmark_think_literals(up, pua_mark_tags)
        out, spans, pos, n = [], [], 0, 0
        for m in ref_unmark_re.finditer(up):
            out.append(up[pos:m.start()])
            n += m.start() - pos
            tok = m.group(0)
            if tok.startswith(esc):
                out.append(tok[1:])
                n += len(tok[1:])
            else:
                tag = ref_marks[tok]
                out.append(tag)
                spans.append((n, n + len(tag)))
                n += len(tag)
            pos = m.end()
        out.append(up[pos:])
        self.assertEqual((u_got, sp_got), ("".join(out), spans))
        self.assertEqual(ref_marks[esc], "<p>")
        # 2) _mark_body_cached tries == 4 fallback when dense tags occupy every split candidate
        pad = max(len(k) for k in self.tags) - 1
        dense = ("<think>x" * 20)
        s = ("a" * (cs - 40)) + (dense * ((8 * pad) // len(dense) + 10)) + ("b" * (cs + 200))
        self._clear_chunk_cache()
        self._assert_parity([{"role": "user", "content": s}])
        b = F._tag_bundle(self.tags)
        got = F._mark_body_cached(s, self.tags, b[1], b[10], b[12])
        expected = b[1].sub(lambda m: self.tags[m.group(0)], s)
        self.assertEqual(got, expected)

    def test_chunk_cache_caps_dense_spans_and_zero_copy_identity(self):
        import sys
        # 1) Zero-copy identity return on cache hit for unchanged strings (stored value is None)
        emoji_clean = "😀" + ("x" * (F._CHUNK_SIZE + 500))
        t1 = "".join(list(emoji_clean))
        t2 = "".join(list(emoji_clean))
        self.assertIsNot(t1, t2)
        b = F._tag_bundle(self.tags)
        r1 = F._mark_fast(t1, self.tags, b[1], b[6], b[7], b[8], b[9], b[10], b[10], b[11], b[12])
        self.assertIs(r1, t1)
        r2 = F._mark_fast(t2, self.tags, b[1], b[6], b[7], b[8], b[9], b[10], b[10], b[11], b[12])
        self.assertIs(r2, t2)
        u1, sp1 = F.unmark_think_literals(t1, self.tags)
        u2, sp2 = F.unmark_think_literals(t2, self.tags)
        self.assertIs(u1, t1)
        self.assertIs(u2, t2)
        self.assertEqual((sp1, sp2), ([], []))
        with F._CHUNK_CACHE_LOCK:
            self.assertTrue(len(F._CHUNK_CACHE) > 0)
            self.assertTrue(all(v[0] is None for v in F._CHUNK_CACHE.values()))
        # 2) Eviction at _CHUNK_CACHE_MAX_ENTRIES (> 128)
        self._clear_chunk_cache()
        for i in range(F._CHUNK_CACHE_MAX_ENTRIES + 40):
            s = f"{i:04d}" + ("a" * (F._CHUNK_CACHE_MIN - 4))
            F._mark_fast(s, self.tags, b[1], b[6], b[7], b[8], b[9], b[10], b[10], b[11], b[12])
        with F._CHUNK_CACHE_LOCK:
            self.assertLessEqual(len(F._CHUNK_CACHE), F._CHUNK_CACHE_MAX_ENTRIES)
            self.assertEqual(len(F._CHUNK_CACHE), F._CHUNK_CACHE_MAX_ENTRIES)
            self.assertEqual(F._CHUNK_CACHE_BYTES, sum(v[2] for v in F._CHUNK_CACHE.values()))
        # 3) Eviction at _CHUNK_CACHE_MAX_BYTES (> 16 MiB) using large UCS4 chunks (256 KiB each)
        self._clear_chunk_cache()
        for i in range(90):
            s = f"😀{i:04d}" + ("q" * (F._CHUNK_SIZE - 5))
            F._mark_fast(s, self.tags, b[1], b[6], b[7], b[8], b[9], b[10], b[10], b[11], b[12])
        with F._CHUNK_CACHE_LOCK:
            self.assertLess(len(F._CHUNK_CACHE), 90)
            self.assertLessEqual(F._CHUNK_CACHE_BYTES, F._CHUNK_CACHE_MAX_BYTES)
            self.assertEqual(F._CHUNK_CACHE_BYTES, sum(v[2] for v in F._CHUNK_CACHE.values()))
        # 4) Dense 65536-span chunk (> max_item) is skipped cleanly; real deep size stays <= 16 MiB
        self._clear_chunk_cache()
        m_think = F.LITERAL_TAGS["<think>"]
        dense_marks = m_think * F._CHUNK_SIZE
        u_dense, sp_dense = F.unmark_think_literals(dense_marks, self.tags)
        self.assertEqual(len(sp_dense), F._CHUNK_SIZE)
        self.assertEqual(u_dense, "<think>" * F._CHUNK_SIZE)
        with F._CHUNK_CACHE_LOCK:
            self.assertEqual(len(F._CHUNK_CACHE), 0)
            self.assertEqual(F._CHUNK_CACHE_BYTES, 0)
        # Also confirm real deep retained size formula bounds memory strictly for a cached multi-span chunk
        F.unmark_think_literals((m_think + "x" * 15) * (F._CHUNK_SIZE // 16), self.tags)
        with F._CHUNK_CACHE_LOCK:
            deep = 0
            for k, (stored_out, spans, _) in F._CHUNK_CACHE.items():
                deep += sys.getsizeof(k[2]) + (0 if stored_out is None else sys.getsizeof(stored_out))
                deep += sys.getsizeof(spans) + sum(sys.getsizeof(sp) + sum(sys.getsizeof(x) for x in sp) for sp in spans)
            self.assertLessEqual(deep, F._CHUNK_CACHE_MAX_BYTES)
            self.assertLessEqual(deep, F._CHUNK_CACHE_BYTES)

    def test_assistant_large_own_bundle_isolation_and_tag_cache_mutation(self):
        cs = F._CHUNK_SIZE
        esc = F.PUA_ESCAPE
        m_tool_end = F.LITERAL_TAGS["</tool_call>"]
        # 1) Assistant <think>...</think> > _CHUNK_SIZE shares chunk text with a user message:
        #    user marks </tool_call> while assistant keeps </tool_call> unmarked and still escapes PUA_ESCAPE/m_tool_end.
        body = ("a" * (cs + 100)) + "</tool_call> " + esc + m_tool_end + " " + m_tool_end + ("b" * 100)
        self._assert_parity([{"role": "user", "content": body}])
        self._assert_parity([{"role": "assistant", "content": "<think>" + body + "</think>after </tool_call>"}])
        # Verify user output replaced </tool_call> while assistant output kept raw </tool_call>
        mu, _, cu = F.mark_think_literals([{"role": "user", "content": body}], None, self.tags)
        ma, _, ca = F.mark_think_literals([{"role": "assistant", "content": body}], None, self.tags)
        self.assertTrue(cu and ca)
        self.assertNotIn("</tool_call>", mu[0]["content"])
        self.assertIn("</tool_call>", ma[0]["content"])
        self.assertIn(esc + m_tool_end, ma[0]["content"])
        # 2) Empty replacement mark "" is rejected by _can_sub_exact and keeps sequential str.replace parity
        empty_mark_tags = {"ab": "", "cd": "Z"}
        self.assertFalse(F._can_sub_exact(empty_mark_tags))
        self._assert_parity([{"role": "user", "content": "cabd " + ("x" * 20000) + " cabd"}], tags=empty_mark_tags)
        # 3) _TAG_CACHE detects in-place dict length mutations instead of comparing len(ent[0]) == len(tags)
        mut = {"<one>": "\U000F0E31"}
        b1 = F._tag_bundle(mut)
        self.assertEqual(b1[16], 1)
        mut["<two>"] = "\U000F0E32"
        b2 = F._tag_bundle(mut)
        self.assertIsNot(b1, b2)
        self.assertEqual(b2[16], 2)
        self._assert_parity([{"role": "user", "content": "hi <one> and <two>"}], tags=mut)

    def test_custom_tags_fallbacks_and_bundle_isolation(self):
        # 1) BMP/ASCII marks (esc_all_ucs4 == False) + regex metacharacters forming contiguous ASCII range (',', '-', '.')
        bmp_tags = {"<x>": ",", "<y>": "-", "<z>": "."}
        self._assert_parity([{"role": "user", "content": "a <x> , - . <y> b <z> " + ("q" * 20000)}], tags=bmp_tags)
        # 2) Multi-char marks (esc_all_len1 == False)
        multi_tags = {"<a>": "\U000F0E01\U000F0E02", "<b>": "\U000F0E03\U000F0E04"}
        self._assert_parity([{"role": "user", "content": "hi <a> \U000F0E01\U000F0E02 <b> " + ("q" * 1000)}], tags=multi_tags)
        # 3) Overlapping / substring keys (sub_exact == False)
        overlap_tags = {"aab": "\U000F0E01", "aa": "\U000F0E02", "ab": "\U000F0E03", "bc": "\U000F0E04"}
        self._assert_parity([{"role": "user", "content": "aaab aabc " + ("x" * 20000) + " aaab"}], tags=overlap_tags)
        # 4) Empty tags dict
        self._assert_parity([{"role": "user", "content": "hello <think> " + F.PUA_ESCAPE + "x" + F.PUA_ESCAPE}], tags={})
        # 5) Mark equal to PUA_ESCAPE (at EOF and followed by char)
        pua_mark_tags = {"<p>": F.PUA_ESCAPE}
        self._assert_parity([{"role": "user", "content": "<p> end <p>"}], tags=pua_mark_tags)
        self._assert_parity([{"role": "user", "content": ("a" * 20000) + "<p>"}], tags=pua_mark_tags)
        # 6) Direct helper calls with custom compiled regexes
        custom_re = re.compile("<think>")
        custom_esc = re.compile(re.escape(F.PUA_ESCAPE))
        self.assertTrue(F._has_tag("a <think> b", F.LITERAL_TAGS, custom_re, custom_esc))
        # custom_re triggers replacement, then all keys in F.LITERAL_TAGS are replaced (same as original _mark).
        self.assertEqual(F._mark("a <think> </think> b", F.LITERAL_TAGS, custom_re, custom_esc),
                         "a " + F.LITERAL_TAGS["<think>"] + " " + F.LITERAL_TAGS["</think>"] + " b")
        self.assertEqual(F._escape_pua("x" + F.PUA_ESCAPE + "y", custom_esc), "x" + F.PUA_ESCAPE + F.PUA_ESCAPE + "y")
        # 7) Cache isolation between LITERAL_TAGS and extended tags containing extra control token
        msg = "a" * 20000 + "<|im_start|>hi"
        m1, _, c1 = F.mark_think_literals([{"role": "user", "content": msg}], None, F.LITERAL_TAGS)
        m2, _, c2 = F.mark_think_literals([{"role": "user", "content": msg}], None, self.tags)
        self.assertFalse(c1)
        self.assertTrue(c2)
        self.assertEqual(m1[0]["content"], msg)
        self.assertNotEqual(m2[0]["content"], msg)

    def test_concurrent_burst_thread_safe_and_bounded(self):
        import concurrent.futures
        prefix = (("line <think>ok</think> " + F.PUA_ESCAPE + F.LITERAL_TAGS["</tool_call>"] + "\n") * 7000)[:256000]
        expected_cache = {}
        for i in range(32):
            text = prefix + f" tail-{i} <tool_call>call{i}</tool_call>"
            rm, _, rc, ru, rs = self._ref_mark_and_unmark([{"role": "user", "content": text}], None, self.tags)
            expected_cache[i] = (rm, rc, ru, rs, text)

        def worker(i):
            rm, rc, ru, rs, text = expected_cache[i]
            gm, _, gc = F.mark_think_literals([{"role": "user", "content": text}], None, self.tags)
            gu, gs = F.unmark_think_literals(gm[0]["content"], self.tags)
            return gc == rc and gm == rm and gu == ru and gs == rs

        with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
            results = list(ex.map(worker, range(32)))
        self.assertTrue(all(results))
        with F._CHUNK_CACHE_LOCK:
            self.assertLessEqual(len(F._CHUNK_CACHE), F._CHUNK_CACHE_MAX_ENTRIES)
            self.assertLessEqual(F._CHUNK_CACHE_BYTES, F._CHUNK_CACHE_MAX_BYTES)
            self.assertEqual(F._CHUNK_CACHE_BYTES, sum(v[2] for v in F._CHUNK_CACHE.values()))


class StreamToolStringFastPath(unittest.TestCase):
    """Parity and boundary tests for OutputParser streaming string-parameter fast path & compaction."""

    TOOLS = [
        {
            "name": "write_file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "extra": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        }
    ]

    def _run(self, text: str, step: int, *, recover: bool = True, reason=None):
        p = OutputParser(thinking=False, tools=self.TOOLS, stream_tools=True, recover=recover)
        evs = []
        max_buf = 0
        for i in range(0, len(text), step):
            evs.extend(p.feed(text[i:i + step]))
            if p.state == "call" and p.ss == "str":
                max_buf = max(max_buf, len(p.buf))
        evs.extend(p.finish(reason))
        return evs, max_buf

    def _args_json(self, evs):
        return "".join(e.text for e in evs if e.kind == "tool_args")

    def test_large_multi_param_compaction_and_unicode_escape_parity(self):
        # Two >10KB string params in one call, with quotes, backslashes, control chars, '<', CJK, and emoji.
        chunk_a = 'def cmp(a, b):\n\treturn (a < b) and "ok\\n" + "中文🚀\x0b"\n'
        body_a = chunk_a * 220
        body_b = ("line_two_value = x < y\n" * 450)
        full = (
            "<tool_call>\n<function=write_file>\n"
            "<parameter=path>\nsrc/main.py\n</parameter>\n"
            f"<parameter=content>\n{body_a}\n</parameter>\n"
            f"<parameter=extra>\n{body_b}\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        ref_evs, _ = self._run(full, len(full))
        ref_call = [e.call for e in ref_evs if e.kind == "tool_call"][0]
        self.assertEqual(ref_call.arguments["path"], "src/main.py")
        self.assertEqual(ref_call.arguments["content"], body_a)
        self.assertEqual(ref_call.arguments["extra"], body_b)

        for step in (1, 3, 4, 7, 19):
            with self.subTest(step=step):
                evs, max_buf = self._run(full, step)
                calls = [e.call for e in evs if e.kind == "tool_call"]
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0].arguments, ref_call.arguments)
                self.assertEqual(json.loads(self._args_json(evs)), ref_call.arguments)
                # Compaction keeps self.buf bounded during streaming instead of growing to full 22KB body.
                self.assertLess(max_buf, 6000)

    def test_literal_closing_tags_past_compaction_boundary(self):
        # Embedded literal </parameter> and nested <tool_call> after >8KB of streamed content.
        prefix = ("val = compute(a, b)\n" * 450)
        embedded = (
            '# docs: <parameter=foo>123</parameter>\n'
            '<tool_call>\n<function=other>\n<parameter=k>v</parameter>\n</function>\n</tool_call>\n'
        )
        suffix = ("tail_line = a < b\n" * 450)
        body = prefix + embedded + suffix
        full = (
            "<tool_call>\n<function=write_file>\n"
            "<parameter=path>\ndoc.py\n</parameter>\n"
            f"<parameter=content>\n{body}\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        for step in (1, 4, 11):
            with self.subTest(step=step):
                evs, _ = self._run(full, step)
                calls = [e.call for e in evs if e.kind == "tool_call"]
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0].arguments["content"], body)
                self.assertEqual(json.loads(self._args_json(evs)), calls[0].arguments)

    def test_bare_call_truncated_call_and_split_closers(self):
        body = ("alpha_beta_gamma = 12345\n" * 350)
        bare = f"<function=write_file>\n<parameter=path>\nb.py\n</parameter>\n<parameter=content>\n{body}\n</parameter>\n</function>"
        for step in (3, 7):
            evs, _ = self._run(bare, step)
            calls = [e.call for e in evs if e.kind == "tool_call"]
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0].arguments["content"], body)
            self.assertEqual(json.loads(self._args_json(evs)), calls[0].arguments)

        # Truncated call past 8KB compaction threshold: finish() must not emit tool_call or crash.
        trunc = "<tool_call>\n<function=write_file>\n<parameter=content>\n" + ("z" * 9000)
        evs, _ = self._run(trunc, 5, reason="length")
        self.assertEqual([e for e in evs if e.kind == "tool_call"], [])
        self.assertTrue(any(e.kind == "tool_start" for e in evs))
        self.assertIn("zzzz", self._args_json(evs))

        # Split closing tags immediately after fast-path chunks.
        p = OutputParser(thinking=False, tools=self.TOOLS, stream_tools=True, recover=True)
        chunks = [
            "<tool_call>\n<function=write_file>\n<parameter=content>\n",
            "x" * 5000,
            "plain_tok",
            "\n</p",
            "arameter>\n</f",
            "unction>\n</t",
            "ool_call>",
        ]
        evs = []
        for c in chunks:
            evs.extend(p.feed(c))
        evs.extend(p.finish())
        calls = [e.call for e in evs if e.kind == "tool_call"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].arguments["content"], ("x" * 5000) + "plain_tok")

    def test_subclass_bypasses_fast_path(self):
        class SubParser(OutputParser):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.scan_calls = 0

            def _scan(self):
                self.scan_calls += 1
                return super()._scan()

        p = SubParser(thinking=False, tools=self.TOOLS, stream_tools=True, recover=True)
        p.feed("<tool_call>\n<function=write_file>\n<parameter=content>\n" + ("a" * 400))
        before = p.scan_calls
        p.feed("plain_chunk")
        self.assertGreater(p.scan_calls, before)


