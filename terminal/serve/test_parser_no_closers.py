"""upstream #10203: recover tool calls written without any </parameter> (or </function>) closers.

    python -m unittest serve.test_parser_no_closers
"""
import unittest

from serve.frontend import OutputParser


EDIT_TOOLS = [{
    "name": "edit",
    "parameters": {
        "type": "object",
        "properties": {
            "oldString": {"type": "string"},
            "newString": {"type": "string"},
            "path": {"type": "string"},
        },
    },
}]

NO_CLOSERS = (
    "<tool_call>\n"
    "<function=edit>\n"
    "<parameter=oldString>\n"
    "old line 1\nold line 2\n"
    "<parameter=newString>\n"
    "new line 1\nnew line 2\n"
    "<parameter=path>\n"
    "/home/user/report_release.go\n"
    "</tool_call>"
)

NO_PARAM_CLOSERS_WITH_FUNC_END = (
    "<tool_call>\n"
    "<function=edit>\n"
    "<parameter=oldString>\n"
    "alpha\n"
    "<parameter=newString>\n"
    "beta\n"
    "<parameter=path>\n"
    "/tmp/a.go\n"
    "</function>\n"
    "</tool_call>"
)


class ParserNoParameterClosers(unittest.TestCase):
    def _run(self, text: str, *, step: int, stream_tools: bool, recover: bool = True, reason: str = "stop"):
        p = OutputParser(thinking=False, tools=EDIT_TOOLS, stream_tools=stream_tools, recover=recover)
        ev = []
        for k in range(0, len(text), step):
            ev += p.feed(text[k:k + step])
        ev += p.finish(reason)
        return ev

    def test_recovers_call_with_no_parameter_or_function_closers(self):
        want = {
            "oldString": "old line 1\nold line 2",
            "newString": "new line 1\nnew line 2",
            "path": "/home/user/report_release.go",
        }
        for stream_tools in (False, True):
            for step in (1, 3, 17, 100000):
                with self.subTest(stream_tools=stream_tools, step=step):
                    ev = self._run(NO_CLOSERS, step=step, stream_tools=stream_tools)
                    calls = [e.call for e in ev if e.kind == "tool_call"]
                    self.assertEqual([(c.name, c.arguments) for c in calls], [("edit", want)])
                    self.assertEqual("".join(e.text for e in ev if e.kind == "content"), "")

    def test_recovers_call_with_function_end_but_no_parameter_closers(self):
        want = {"oldString": "alpha", "newString": "beta", "path": "/tmp/a.go"}
        for stream_tools in (False, True):
            for step in (1, 7, 100000):
                with self.subTest(stream_tools=stream_tools, step=step):
                    ev = self._run(NO_PARAM_CLOSERS_WITH_FUNC_END, step=step, stream_tools=stream_tools)
                    calls = [e.call for e in ev if e.kind == "tool_call"]
                    self.assertEqual([(c.name, c.arguments) for c in calls], [("edit", want)])

    def test_without_recover_stays_plain_content(self):
        ev = self._run(NO_CLOSERS, step=100000, stream_tools=False, recover=False)
        self.assertEqual([e.call for e in ev if e.kind == "tool_call"], [])
        self.assertIn("<function=edit>", "".join(e.text for e in ev if e.kind == "content"))

    def test_truncated_without_call_end_is_not_executed(self):
        cut = NO_CLOSERS.removesuffix("</tool_call>")
        ev = self._run(cut, step=100000, stream_tools=False, recover=True, reason="length")
        self.assertEqual([e.call for e in ev if e.kind == "tool_call"], [])

    def test_literal_call_end_before_trailing_prose_is_not_split(self):
        # An incomplete call containing literal `</tool_call>` followed by prose must NOT execute early.
        bad = "<tool_call><function=edit><parameter=oldString>incomplete </tool_call> prose</par"
        ev = self._run(bad, step=100000, stream_tools=False, recover=True)
        self.assertEqual([e.call for e in ev if e.kind == "tool_call"], [])
        self.assertEqual("".join(e.text for e in ev if e.kind == "content"), bad)

    def test_literal_call_end_inside_value_uses_final_closer(self):
        text = "<tool_call><function=edit><parameter=oldString>literal </tool_call> prose</tool_call>"
        ev = self._run(text, step=100000, stream_tools=False, recover=True)
        calls = [e.call for e in ev if e.kind == "tool_call"]
        self.assertEqual([(c.name, c.arguments) for c in calls], [("edit", {"oldString": "literal </tool_call> prose"})])


if __name__ == "__main__":
    unittest.main()
