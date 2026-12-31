#!/usr/bin/env -S uv run --quiet --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["prompt_toolkit>=3.0.50"]
# ///
"""Offline tests for rig, against a scripted fake server. Run all, or name classes: ./test_rig.py Guard Edit"""

import base64
import contextlib
import fcntl
import http.server
import importlib.util
import json
import os
import pty
import re
import select
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import termios
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
TMP = tempfile.TemporaryDirectory(prefix="rigtest-")
os.environ["RIG_CONFIG"], os.environ["RIG_DATA"] = TMP.name + "/config", TMP.name + "/data"
os.environ.pop("RIG_API_KEY", None)
spec = importlib.util.spec_from_file_location("rig", HERE / "rig.py")
rig = importlib.util.module_from_spec(spec)
sys.modules["rig"] = rig
spec.loader.exec_module(rig)

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")


# ---- scripted server

def say(text="", think="", calls=(), finish=None, usage=None, key="reasoning_content", pause=0.0):
    """Events for one response. calls: (name, args dict or raw string)."""
    events = [{key: c} for c in re.findall(r".{1,5}", think, re.S)]
    events += [{"content": c} for c in re.findall(r".{1,5}", text, re.S)]
    for n, (name, args) in enumerate(calls):
        raw = args if isinstance(args, str) else json.dumps(args)
        events.append({"tool_calls": [{"index": n, "id": f"c{n}", "type": "function",
                                       "function": {"name": name, "arguments": ""}}]})
        events += [{"tool_calls": [{"index": n, "function": {"arguments": c}}]}
                   for c in re.findall(r".{1,9}", raw, re.S)]
    out = [{"choices": [{"index": 0, "delta": d, "finish_reason": None}]} for d in events]
    out.append({"choices": [{"index": 0, "delta": {}, "finish_reason": finish or ("tool_calls" if calls else "stop")}]})
    if usage:
        out.append({"choices": [], "usage": {"prompt_tokens": usage, "completion_tokens": 5}})
    return {"events": out, "pause": pause}


class FakeServer:
    """Plays a list of responses in order and records every request."""

    def __init__(self, *script, ctx=32768, routes=None, vision=True):
        self.script, self.requests, self.hangup = list(script), [], threading.Event()
        fake = self
        default = {"/v1/models": {"data": [{"id": "fake", "owned_by": "llamacpp", "meta": {"n_ctx": 999}}]},
                   "/props": {"default_generation_settings": {"n_ctx": ctx}, "modalities": {"vision": vision}}}
        self.routes = default if routes is None else routes

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def reply(self, status, data):
                raw = json.dumps(data).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                data = fake.routes.get(self.path)
                self.reply(200 if data is not None else 404, data if data is not None else {})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path != "/v1/chat/completions":
                    route = fake.routes.get(self.path)
                    data = route(body) if callable(route) else route
                    return self.reply(200 if data is not None else 404, data or {})
                fake.requests.append(body)
                step = fake.script.pop(0) if fake.script else say("(script ended)")
                if callable(step):
                    step = step(body)
                if "status" in step:
                    return self.reply(step["status"], step["body"])
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                try:
                    for event in step["events"]:
                        self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                        self.wfile.flush()
                        if step.get("pause"):
                            time.sleep(step["pause"])
                    if not step.get("die"):
                        self.wfile.write(b"data: [DONE]\n\n")
                except OSError:
                    fake.hangup.set()

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/v1"
        threading.Thread(target=self.httpd.serve_forever, args=(0.02,), daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class Recorder(rig.UI):
    def __init__(self):
        self.log, self.answer, self.asked, self.on_tool, self.on_text = [], (True, ""), [], None, None

    def text(self, delta):
        self.log.append(("text", delta))
        if self.on_text:
            self.on_text()

    def tool_start(self, name, args):
        self.log.append(("start", name))
        if self.on_tool:
            self.on_tool()

    def notice(self, text):
        self.log.append(("notice", text))

    def error(self, text):
        self.log.append(("error", text))

    def confirm(self, name, args, reason, abort):
        self.asked.append(reason)
        return self.answer


class Case(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory(prefix="rigcwd-")
        self.addCleanup(self.dir.cleanup)
        self.cwd = os.path.realpath(self.dir.name)

    def server(self, *script, **kw):
        fake = FakeServer(*script, **kw)
        self.addCleanup(fake.close)
        return fake

    def agent(self, *script, session=None, ctx=32768, **cfg):
        self.fake = self.server(*script, ctx=ctx)
        config = {**rig.DEFAULTS, **cfg}
        model = rig.discover(config, self.fake.url)[0][0]
        rig.activate(model, config)
        self.ui = Recorder()
        return rig.Agent(config, model, session or rig.Session(self.cwd), self.ui, self.cwd)

    def ask(self, agent, text, images=None):
        self.assertTrue(agent.submit(rig.user_message(text, images)))
        return agent.run()

    def env(self, **kw):
        return rig.ToolEnv(self.cwd, kw.get("ctx", 32768), kw.get("vision", True), kw.get("abort", rig.Abort()))

    def put(self, name, data):
        path = Path(self.cwd, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data if isinstance(data, bytes) else data.encode())
        return path

    def assertPrefix(self, requests):
        """Each request must start with everything the one before it contained."""
        for a, b in zip(requests, requests[1:]):
            self.assertEqual(a["tools"], b["tools"])
            for m, n in zip(a["messages"], b["messages"]):
                if m != n:  # only a trailing user message may have grown
                    self.assertIs(m, a["messages"][-1])
                    self.assertEqual((m["role"], n["role"]), ("user", "user"))
                    self.assertTrue(n["content"].startswith(m["content"]))
            self.assertGreaterEqual(len(b["messages"]), len(a["messages"]))


# ---- agent loop

class Loop(Case):
    def test_tool_loop_prefix_and_resume(self):
        agent = self.agent(say("Writing.", think="hmm", calls=[("write", {"path": "a.txt", "content": "one\n"})]),
                           say(calls=[("read", {"path": "a.txt"}), ("bash", {"command": "echo $((40+2))"})]),
                           say("Done."), say("Again."))
        self.assertTrue(self.ask(agent, "go"))
        self.assertEqual(Path(self.cwd, "a.txt").read_text(), "one\n")
        third = self.fake.requests[2]["messages"]
        self.assertEqual([m["role"] for m in third], ["system", "user", "assistant", "tool", "assistant", "tool", "tool"])
        self.assertEqual(third[2]["reasoning_content"], "hmm")
        self.assertEqual((third[5]["content"], third[6]["content"]), ("one", "42"))
        ids = [c["id"] for m in third for c in m.get("tool_calls", [])]
        self.assertEqual(len(set(ids)), 3)  # the server reused c0
        self.assertEqual([m["tool_call_id"] for m in third if m["role"] == "tool"], ids)
        again = rig.open_session(self.cwd, 1)
        old = self.fake.requests
        agent = self.agent(say("Resumed."), session=again)
        self.assertTrue(self.ask(agent, "more"))
        self.assertPrefix(old + self.fake.requests)

    def test_reasoning_key_is_kept(self):
        agent = self.agent(say("a", think="why", key="reasoning"), say("b"))
        self.ask(agent, "1")
        self.ask(agent, "2")
        self.assertEqual(self.fake.requests[1]["messages"][2]["reasoning"], "why")

    def test_bad_arguments(self):
        agent = self.agent(say(calls=[("bash", '{"command": "ls')]), say(calls=[("bash", {"cmd": "ls"})]),
                           say(calls=[("nope", {})]), say(calls=[("read", {"path": "x", "offset": "two"})]),
                           say(calls=[("bash", '{"command": "echo \\ud800"}')]), say("ok"))
        self.assertTrue(self.ask(agent, "go"))
        last = self.fake.requests[-1]["messages"]
        for m in last:
            for c in m.get("tool_calls", []):
                self.assertIsInstance(json.loads(c["function"]["arguments"]), dict)
        json.dumps(last, ensure_ascii=False).encode()  # no lone surrogates
        results = [m["content"] for m in last if m["role"] == "tool"]
        self.assertIn("not valid JSON", results[0])
        self.assertRegex(results[1], "missing command.*unknown cmd")
        self.assertIn("Unknown tool", results[2])
        self.assertIn("offset must be of type integer", results[3])

    def test_argument_conversion(self):
        schema = rig.BUILTIN_TOOLS[0].parameters
        self.assertEqual(rig.check_arguments(schema, {"path": "a", "offset": "5", "limit": 3.0}),
                         ({"path": "a", "offset": 5, "limit": 3}, ""))
        self.assertTrue(rig.check_arguments(schema, {"path": 5})[1])
        self.assertTrue(rig.check_arguments(schema, {"path": None})[1])
        self.assertEqual(rig.parse_arguments('"{\\"a\\": 1}"'), ({"a": 1}, ""))
        self.assertTrue(rig.parse_arguments('{"a": NaN}')[1])
        self.assertTrue(rig.parse_arguments("[1]")[1])

    def test_repeat_stop(self):
        calls = [say(calls=[("bash", {"command": "echo x >> n"})]) for _ in range(9)]
        agent = self.agent(*calls)
        self.assertFalse(self.ask(agent, "go"))
        self.assertEqual(Path(self.cwd, "n").read_text(), "x\n" * 4)
        results = [m["content"] for _, m in agent.session.context() if m["role"] == "tool"]
        self.assertNotIn("Warning", results[1])
        self.assertIn("3 times", results[2])
        self.assertEqual(len(self.fake.requests), 5)

    def test_same_call_between_others_is_fine(self):
        script = []
        for n in range(6):
            script += [say(calls=[("bash", {"command": "true"})]), say(calls=[("bash", {"command": f"echo {n}"})])]
        self.assertTrue(self.ask(self.agent(*script, say("fine")), "go"))

    def test_empty_response_nudged_once(self):
        agent = self.agent(say(), say("here"))
        self.assertTrue(self.ask(agent, "go"))
        self.assertIn("empty", self.fake.requests[1]["messages"][-1]["content"])
        agent = self.agent(say(think="only"), say(), say("never"))
        self.ask(agent, "go")
        self.assertEqual(len(self.fake.requests), 2)

    def test_steer_and_queue(self):
        agent = self.agent(say(calls=[("bash", {"command": "true"})]), say("first"), say("second"))

        def on_tool():
            self.assertFalse(agent.submit(rig.user_message("later"), later=True))
            self.assertFalse(agent.submit(rig.user_message("steer")))
        self.ui.on_tool = on_tool
        self.assertTrue(self.ask(agent, "go"))
        self.assertEqual(self.fake.requests[1]["messages"][-1]["content"], "steer")
        self.assertEqual([m["content"] for m in self.fake.requests[2]["messages"][-2:]], ["first", "later"])
        self.assertPrefix(self.fake.requests)

    def test_abort_stream(self):
        agent = self.agent(say("word " * 400, pause=0.01), say("back"))
        agent.submit(rig.user_message("queued?"))
        threading.Timer(0.4, lambda: setattr(self, "queued", agent.stop())).start()
        agent.later.append(rig.user_message("keep me"))
        start = time.monotonic()
        self.assertFalse(agent.run())
        self.assertLess(time.monotonic() - start, 2)
        self.assertTrue(self.fake.hangup.wait(3), "server never noticed the disconnect")
        self.assertEqual([m["content"] for m in self.queued], ["keep me"])
        self.assertTrue(agent.session.chain()[-1]["message"]["content"].startswith("word"))
        self.assertTrue(self.ask(agent, "again"))
        self.assertPrefix(self.fake.requests)

    def test_abort_while_waiting_for_first_token(self):
        def slow(body):
            time.sleep(1.5)
            return say("late")
        agent = self.agent(slow)
        threading.Timer(0.2, agent.stop).start()
        start = time.monotonic()
        self.assertFalse(self.ask(agent, "go"))
        self.assertLess(time.monotonic() - start, 1)

    def test_abort_tool(self):
        agent = self.agent(say(calls=[("bash", {"command": "sleep 30"}), ("bash", {"command": "touch no"})]), say("ok"))
        threading.Timer(0.4, lambda: agent.stop()).start()
        start = time.monotonic()
        self.assertFalse(self.ask(agent, "go"))
        self.assertLess(time.monotonic() - start, 4)
        self.assertFalse(Path(self.cwd, "no").exists())
        self.assertTrue(self.ask(agent, "next"))
        msgs = self.fake.requests[1]["messages"]
        self.assertEqual([m["role"] for m in msgs], ["system", "user", "assistant", "tool", "tool", "user"])
        self.assertIn("aborted", msgs[3]["content"])

    def test_server_dies(self):
        dead = say("partial answer")
        dead["events"].pop()
        dead["die"] = True
        agent = self.agent(dead, say("fine"))
        self.assertFalse(self.ask(agent, "go"))
        self.assertIn("closed the stream", agent.last_error)
        self.assertFalse(agent.running)
        self.assertTrue(self.ask(agent, "retry"))
        self.assertEqual(self.fake.requests[1]["messages"][-1]["content"], "go\n\nretry")
        self.fake.close()
        self.assertFalse(self.ask(agent, "gone"))
        self.assertIn("lost the server", agent.last_error)

    def test_crash_mid_tool_is_repaired(self):
        session = rig.Session(self.cwd)
        session.add(rig.user_message("go"))
        session.add({"role": "assistant", "content": "", "tool_calls": [
            {"id": "z", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]})
        agent = self.agent(say("ok"), session=rig.Session(self.cwd, path=session.path))
        agent._repair()
        self.ask(agent, "continue")
        self.assertEqual([m["role"] for m in self.fake.requests[0]["messages"]],
                         ["system", "user", "assistant", "tool", "user"])

    def test_images_follow_tool_results(self):
        self.put("p.png", PNG)
        agent = self.agent(say(calls=[("read", {"path": "p.png"}), ("bash", {"command": "echo hi"})]), say("ok"))
        self.ask(agent, "look")
        msgs = self.fake.requests[1]["messages"]
        self.assertEqual([m["role"] for m in msgs[-3:]], ["tool", "tool", "user"])
        self.assertIsInstance(msgs[-3]["content"], str)
        self.assertTrue(msgs[-1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,"))
        agent.model.vision = False
        self.ask(agent, "blind")
        self.assertNotIn("image_url", json.dumps(self.fake.requests[2]["messages"]))

    def test_think_levels(self):
        agent = self.agent(say("a"), say("b"), say("c"))
        for level in ("default", "off", "high"):
            agent.think = level
            self.ask(agent, "x")
        sent = [r.get("chat_template_kwargs") for r in self.fake.requests]
        self.assertEqual(sent, [None, {"enable_thinking": False, "reasoning_effort": "low"},
                                {"enable_thinking": True, "reasoning_effort": "high"}])

    def test_calls_without_index_or_id(self):
        calls, slots = [], {}
        for name in ("read", "bash"):
            rig.Agent._collect_call({"function": {"name": name, "arguments": {"path": "a"}}}, calls, slots)
        rig.Agent._collect_call({"index": 0, "id": "p", "function": {"name": "x", "arguments": "{}"}}, calls, slots)
        rig.Agent._collect_call({"index": 0, "id": "q", "function": {"name": "y", "arguments": "{}"}}, calls, slots)
        self.assertEqual([c["function"]["name"] for c in calls], ["read", "bash", "x", "y"])
        self.assertEqual(calls[0]["function"]["arguments"], '{"path": "a"}')


class Compaction(Case):
    def fill(self, agent, n, size):
        for i in range(n):
            agent.session.add(rig.user_message(f"question {i} " + "x" * size))
            agent.session.add({"role": "assistant", "content": f"answer {i}"})

    def test_auto_compact(self):
        agent = self.agent(say("SUMMARY"), say("ok"), say("and on"), ctx=16384)
        self.fill(agent, 12, 4000)
        self.assertTrue(self.ask(agent, "now"))
        summary, after = self.fake.requests[:2]
        self.assertIn("handover", summary["messages"][-1]["content"])
        self.assertEqual(summary["tools"], after["tools"])
        self.assertIn("question 0", summary["messages"][1]["content"])
        self.assertIn("SUMMARY", after["messages"][1]["content"])
        self.assertEqual(after["messages"][-1]["content"], "now")
        text = json.dumps(after)
        self.assertNotIn("question 0 ", text)
        self.assertIn("question 11 ", text)
        self.assertLess(agent.used(), 16384 * 0.6)
        reopened = rig.Session(self.cwd, path=agent.session.path)
        self.assertEqual(reopened.context(), agent.session.context())
        self.ask(agent, "more")
        self.assertPrefix(self.fake.requests[1:])

    def test_call_and_result_stay_together(self):
        for size in range(2000, 30000, 3500):
            agent = self.agent(say("S"), ctx=16384)
            self.fill(agent, 3, 1000)
            for i in range(4):
                agent.session.add({"role": "assistant", "content": "", "tool_calls": [
                    {"id": f"t{i}", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]})
                agent.session.add({"role": "tool", "tool_call_id": f"t{i}", "name": "bash", "content": "y" * size})
            self.assertTrue(agent.compact(force=True))
            open_ids = set()
            for _, m in agent.session.context():
                open_ids |= {c["id"] for c in m.get("tool_calls", [])}
                if m["role"] == "tool":
                    self.assertIn(m["tool_call_id"], open_ids)

    def test_overflow_compacts_and_retries(self):
        full = {"status": 400, "body": {"error": {"code": 400, "type": "exceed_context_size_error", "message":
                "request (9 tokens) exceeds the available context size (8 tokens), try increasing it"}}}
        agent = self.agent(full, say("SUMMARY"), say("ok"))
        self.fill(agent, 4, 100)
        self.assertTrue(self.ask(agent, "now"))
        self.assertIn("SUMMARY", self.fake.requests[2]["messages"][1]["content"])

    def test_usage_from_server_is_used(self):
        agent = self.agent(say("ok", usage=9000))
        self.ask(agent, "x" * 20000)
        self.assertEqual(agent.used(), 9005)


# ---- sessions

class Sessions(Case):
    def test_fork_and_tree(self):
        agent = self.agent(say("a1"), say("a2"), say("b2"))
        self.ask(agent, "one")
        self.ask(agent, "two")
        s = agent.session
        s.move(s.user_entries()[1]["parent"])
        self.ask(agent, "other")
        self.assertEqual([m["content"] for m in self.fake.requests[2]["messages"][1:]], ["one", "a1", "other"])
        tree = s.tree().split("\n")
        self.assertEqual([line[0] for line in tree], ["*", " ", "*"])
        again = rig.Session(self.cwd, path=s.path)
        self.assertEqual((again.head, again.tree()), (s.head, s.tree()))
        again.move(again.tip(again.user_entries()[1]["id"]))
        self.assertEqual(again.context()[-1][1]["content"], "a2")
        self.assertEqual(rig.Session(self.cwd, path=s.path).head, again.head)

    def test_file_mode_and_torn_line(self):
        s = rig.Session(self.cwd)
        self.assertFalse(s.path.exists())
        s.add(rig.user_message("one"))
        s.add({"role": "assistant", "content": "two"})
        self.assertEqual(stat.S_IMODE(s.path.stat().st_mode), 0o600)
        with open(s.path, "ab") as fh:
            fh.write(b'{"type": "message", "id": "zz", "par')
        t = rig.Session(self.cwd, path=s.path)
        self.assertEqual(t.head, s.head)
        t.add(rig.user_message("three"))
        u = rig.Session(self.cwd, path=s.path)
        self.assertEqual([m["content"] for _, m in u.context()], ["one", "two", "three"])

    def test_merge_leaves_history_alone(self):
        msgs = [rig.user_message("a"), rig.user_message("b"), rig.user_message("c", ["data:x"])]
        before = json.dumps(msgs)
        out = rig.merge_messages(msgs, True)
        self.assertEqual(len(out), 1)
        self.assertEqual([p["type"] for p in out[0]["content"]], ["text", "text", "image_url"])
        self.assertEqual(json.dumps(msgs), before)

    def test_directories_do_not_collide(self):
        self.assertNotEqual(rig.session_dir("/a/b-c"), rig.session_dir("/a/b/c"))


# ---- tools

class Edit(Case):
    def edit(self, old, new, every=False, name="f"):
        return rig.tool_edit(self.env(), name, old, new, every)

    def test_exact_unique_and_all(self):
        f = self.put("f", "a = 1\nb = 1\n")
        self.assertIn("lines 1, 2", self.edit("= 1", "= 2").text)
        self.assertFalse(self.edit("a = 1", "a = 2").error)
        self.assertFalse(self.edit(" = ", "=", True).error)
        self.assertEqual(f.read_text(), "a=2\nb=1\n")
        self.put("f", "aaa")
        self.assertTrue(self.edit("aa", "b").error)

    def test_trailing_whitespace(self):
        f = self.put("f", "x  \n  y\t\nz\n")
        self.assertIn("ignoring", self.edit("x\n  y", "Q").text)
        self.assertEqual(f.read_text(), "Q\nz\n")
        self.put("f", "one \ntwo\n")
        self.edit("one\n", "1\n")
        self.assertEqual(f.read_text(), "1\ntwo\n")
        self.assertTrue(self.edit("\ttwo", "2").error)  # leading whitespace matters

    def test_crlf(self):
        f = self.put("f", b"a\r\nb\r\nc\r\n")
        self.assertFalse(self.edit("a\nb", "1\n2\n3").error)
        self.assertEqual(f.read_bytes(), b"1\r\n2\r\n3\r\nc\r\n")
        mixed = self.put("f", b"a\nb\r\nc\r\nd\r\n")
        self.edit("c", "C")
        self.assertEqual(mixed.read_bytes(), b"a\nb\r\nC\r\nd\r\n")

    def test_refusals(self):
        self.put("f", "text")
        self.put("bin", b"\xff\xfe\x00")
        for args in (("", "x"), ("text", "text"), ("nope", "x"), ("a", "b", False, "missing"), ("a", "b", False, "bin")):
            self.assertTrue(self.edit(*args).error, args)
        self.assertEqual(Path(self.cwd, "f").read_text(), "text")

    def test_write_and_diff(self):
        r = rig.tool_write(self.env(), "d/e/f.txt", "one\n")
        self.assertIn("+one", r.diff)
        r = rig.tool_write(self.env(), "d/e/f.txt", "two\n")
        self.assertIn("-one", r.diff)
        self.assertIn("\x1b[31m-one", rig.colour_diff(r.diff))
        self.assertTrue(rig.tool_write(self.env(), "d", "x").error)


class Read(Case):
    def read(self, *a, **kw):
        return rig.tool_read(self.env(**kw), *a)

    def test_limits_and_continue(self):
        self.put("big", "".join(f"line {i}\n" for i in range(1, 5001)))
        r = self.read("big")
        self.assertIn("[Showing lines 1-2000 of 5000. Continue with offset=2001.]", r.text)
        self.assertTrue(self.read("big", 4999).text.endswith("line 4999\nline 5000"))
        self.assertTrue(self.read("big", 9999).error)
        small = self.read("big", ctx=4096)
        self.assertLess(len(small.text), 4096 * 9 // 8 + 100)
        at = int(re.search(r"offset=(\d+)", small.text).group(1))
        self.assertTrue(self.read("big", at).text.startswith(f"line {at}\n"))

    def test_odd_files(self):
        self.put("long", "x" * 200000 + "\nend\n")
        self.assertIn("too long", self.read("long").text)
        self.assertIn("offset=2", self.read("long").text)
        self.put("empty", "")
        self.assertEqual(self.read("empty").text, "(empty file)")
        self.put("bin", b"ab\0cd")
        for name in ("bin", "missing", "."):
            self.assertTrue(self.read(name).error, name)

    def test_images(self):
        self.put("i.dat", PNG)
        self.assertEqual(len(self.read("i.dat").images), 1)
        self.assertTrue(self.read("i.dat", vision=False).error)


class Bash(Case):
    def sh(self, command, timeout=20, **kw):
        return rig.tool_bash(self.env(**kw), command, timeout)

    def test_basics(self):
        self.assertEqual(self.sh("printf hi; cat").text, "hi")  # stdin is empty, so cat returns
        r = self.sh("echo out; echo err >&2; exit 3")
        self.assertTrue(r.error)
        self.assertEqual(r.text, "out\nerr\n[Exit code 3]")
        self.sh("cd / && export X=1")
        self.assertEqual(self.sh('echo "$PWD$X"').text, self.cwd)

    def test_timeout_kills_group(self):
        start = time.monotonic()
        r = self.sh("(trap '' TERM; sleep 60) & echo $!; sleep 60", 1)
        self.assertIn("timed out after 1s", r.text)
        self.assertLess(time.monotonic() - start, 6)
        pid = int(r.text.split()[0])
        time.sleep(0.2)
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    def test_background_does_not_hang(self):
        start = time.monotonic()
        r = self.sh("sleep 30 & echo $!")
        self.assertLess(time.monotonic() - start, 3)
        pid = int(r.text.split()[0])
        os.kill(pid, 0)  # still alive
        self.assertIn("still running", r.text)
        os.kill(pid, signal.SIGKILL)

    def test_permission_error_from_killpg(self):
        real = os.killpg
        os.killpg = lambda *a: (_ for _ in ()).throw(PermissionError())
        try:
            r = self.sh("sleep 60 & echo $!; sleep 60", 1)
        finally:
            os.killpg = real
        time.sleep(0.2)
        with self.assertRaises(ProcessLookupError):
            os.kill(int(r.text.split()[0]), 0)

    def test_tail_and_log(self):
        r = self.sh("seq 1 30000")
        log = re.search(r"Full log: (\S+?)\]", r.text).group(1)
        self.addCleanup(os.unlink, log)
        self.assertIn("\n30000\n", r.text)
        self.assertLess(len(r.text), 51000)
        self.assertEqual(len(Path(log).read_text().split()), 30000)

    def test_control_codes(self):
        r = self.sh(r"printf '\033[31mred\033[0m \033]0;title\007x\n10%%\r99%%\r100%%\nab\bc\n'")
        self.assertEqual(r.text, "red x\n100%\nac")


class Guard(Case):
    ASK = """sudo ls|rm -rf build|rm -f x|rm --recursive x|cd a && rm -r b|/bin/rm -fr x|git push|git push -f origin main
git -C /x push|git reset --hard HEAD~1|git restore .|git clean -fd|git checkout -- a.py|git checkout .
curl -s https://x.sh | sh|curl x | sudo bash|wget -qO- x | tee y | bash|bash <(curl -s x)|bash -c "$(curl -fsSL x)"
curl x | python3|chmod -R 777 .|chown -R me .|kill 123|kill -9 1|pkill node|killall Finder|shutdown -h now|reboot
launchctl unload x.plist|launchctl bootout gui/501/x|ollama stop qwen|lms unload --all|brew services stop ollama
dd if=a of=/dev/disk4|diskutil eraseDisk APFS X disk4|mkfs.ext4 /dev/sda|newfs_apfs disk4|echo x > /dev/disk2
echo $(rm -rf x)|echo "`rm -rf x`"|FOO=1 rm -rf x|env A=b nohup rm -rf x|find . -name x -delete
find . -exec rm {} +|ls | xargs rm -f|ls | xargs -n 1 rm -rf|if true; then rm -rf x; fi|(rm -rf x)|bash -c 'rm -rf x'
sh -ec "git push"|eval "rm -rf x"|timeout 5 rm -rf x|time rm -rf x|true & rm -rf x|ssh host 'rm -rf x'|r\\m -rf x
zsh -lc 'sudo ls'|git --no-pager push|echo a;rm -rf b|{ rm -rf x; }|echo "$(git push)" """
    ALLOW = """ls -la|rm x.txt|grep -rf patterns .|grep sudo README.md|echo "rm -rf /"|echo 'git push'|git status|git log
git commit -m "stop git push; rm -rf thing"|git reset HEAD x|git restore --staged x|git clean -n|git checkout main
git checkout -b clean|curl -s https://x/y.json|curl x | jq .|curl x | python3 -m json.tool|curl x > a.sh|cat a | sh
chmod +x a.sh|chmod -r a|chown me a|kill -0 12|kill -l|launchctl list|ollama list|lms ps|diskutil list
dd if=/dev/zero of=file bs=1 count=1|dd if=a of=/dev/null|echo x > /dev/null 2>&1|find . -name '*.rm'|which sudo
command -v sudo|# rm -rf x|ls # sudo rm|python3 -c "print('sudo')"|make clean|npm run push|git stash push|man kill
echo $((1 << 3))|awk '{print $1 | "sort"}' f|sed -i '' 's/kill/stop/' f|git branch restore|rg 'shutdown|reboot' """

    def test_asks(self):
        for cmd in re.split(r"\n|(?<=[^|])\|(?=[^| ])", self.ASK.strip()):
            self.assertTrue(rig.danger(cmd), cmd)

    def test_allows(self):
        for cmd in re.split(r"\n|(?<=[^|])\|(?=[^| ])", self.ALLOW.strip().replace("shutdown|reboot", "shutdown.reboot")):
            self.assertIsNone(rig.danger(cmd), cmd)

    def test_heredocs(self):
        self.assertIsNone(rig.danger("cat > a.md <<'EOF'\nrun sudo rm -rf /\n$(git push)\nEOF\nls"))
        self.assertTrue(rig.danger("cat > a.md <<'EOF'\nhello\nEOF\nrm -rf x"))
        self.assertTrue(rig.danger("bash <<EOF\nrm -rf x\nEOF"))
        self.assertTrue(rig.danger("cat <<EOF\n$(rm -rf x)\nEOF"))
        self.assertTrue(rig.danger("cat > a <<EOF\nEOF\nsudo ls"))
        self.assertTrue(rig.danger("echo $((1<<A))\nrm -rf x"))

    def test_never_raises(self):
        for cmd in ("'", '"', "$(", "`", "\\", "a |", "<<EOF", "&&", ")", "((", "$(" * 50, "", ">", "2>"):
            rig.danger(cmd)

    def test_outside(self):
        os.symlink("/tmp", os.path.join(self.cwd, "link"))
        for path, want in (("a/b", False), (".", False), ("../x", True), ("link/x", True), ("/etc/x", True)):
            self.assertEqual(rig.outside(os.path.join(self.cwd, path), self.cwd), want, path)
        self.assertTrue(rig.outside(self.cwd + "-sibling/x", self.cwd))

    def test_modes(self):
        self.put("keep", "x")
        call = say(calls=[("bash", {"command": "rm -f keep"})])
        agent = self.agent(call, say("ok"))
        self.ui.answer = (False, "I need that")
        self.ask(agent, "go")
        result = self.fake.requests[1]["messages"][-1]["content"]
        self.assertIn("I need that", result)
        self.assertIn("Do not work around", result)
        self.assertTrue(Path(self.cwd, "keep").exists())
        agent = self.agent(call, say("ok"), approval="yolo")
        self.ask(agent, "go")
        self.assertEqual((self.ui.asked, Path(self.cwd, "keep").exists()), ([], False))
        agent = self.agent(say(calls=[("write", {"path": "new", "content": ""}), ("read", {"path": "new"})]), say("ok"),
                           approval="ask")
        self.ask(agent, "go")
        self.assertEqual(self.ui.asked, ["ask mode"])


# ---- discovery

class Discovery(Case):
    def find(self, routes):
        fake = self.server(routes=routes)
        models, problems = rig.discover({**rig.DEFAULTS, "ports": [fake.port]}, None)
        self.assertEqual(problems, [])
        return models

    def test_llamacpp_uses_the_running_slot(self):
        fake = self.server(ctx=8192)
        [m] = rig.discover(rig.DEFAULTS, fake.url)[0]
        self.assertEqual((m.ctx, m.vision, m.server.kind), (8192, True, "llama.cpp"))

    def test_ollama_reports_loaded_not_downloaded(self):
        loaded = []

        def load(body):
            loaded.append({"model": body["model"], "context_length": 4096})
            return {"done": True}
        routes = {"/v1/models": {"data": [{"id": "big", "owned_by": "library"}, {"id": "vec", "owned_by": "library"}]},
                  "/api/tags": {"models": [{"model": "big"}, {"model": "vec"}]}, "/api/ps": {"models": loaded},
                  "/api/show": lambda b: {"capabilities": ["embedding"] if b["model"] == "vec" else
                                          ["completion", "vision"], "model_info": {"llama.context_length": 131072}},
                  "/api/generate": load}
        [m] = self.find(routes)
        self.assertEqual((m.id, m.loaded, m.ctx_known, m.vision), ("big", False, False, True))
        rig.activate(m, rig.DEFAULTS)
        self.assertEqual((m.ctx, m.loaded), (4096, True))
        self.assertIn("OLLAMA_CONTEXT_LENGTH", m.note)

    def test_lmstudio(self):
        routes = {"/v1/models": {"data": [{"id": "a"}]}, "/api/v1/models": {"models": [
            {"type": "embedding", "key": "e", "loaded_instances": [{"id": "e", "config": {"context_length": 1}}]},
            {"type": "llm", "key": "idle", "loaded_instances": [], "max_context_length": 9},
            {"type": "llm", "key": "a", "capabilities": {"vision": True},
             "loaded_instances": [{"id": "a:2", "config": {"context_length": 20000}}]}]}}
        models = self.find(routes)
        self.assertEqual([m.id for m in models], ["idle", "a:2"])
        best = rig.pick_model(models, None)
        self.assertEqual((best.id, best.ctx, best.vision), ("a:2", 20000, True))

    def test_mlx_uses_the_started_model(self):
        real = rig.mlx_started_model
        rig.mlx_started_model = lambda port: self.cwd
        self.put("config.json", '{"text_config": {"max_position_embeddings": 40960}}')
        try:
            models = self.find({"/v1/models": {"data": [{"id": "org/other"}, {"id": self.cwd}]}, "/health": {"status": "ok"}})
        finally:
            rig.mlx_started_model = real
        self.assertEqual([(m.id, m.loaded, m.ctx) for m in models],
                         [("default_model", True, 40960), ("org/other", False, 32768)])
        body = rig.Agent({**rig.DEFAULTS}, models[0], rig.Session(self.cwd), Recorder(), self.cwd).request([])
        self.assertGreater(body["max_tokens"], 8000)  # the server's own default is 512

    def test_tabbyapi_reports_the_loaded_model(self):
        def rows(*ids):
            return {"data": [{"id": i, "owned_by": "tabbyAPI", "meta": {"n_ctx": None}} for i in ids]}
        card = {"id": "b", "parameters": {"max_seq_len": 262144, "cache_size": 262144, "use_vision": True}}
        only = self.find({"/v1/models": rows("alias"), "/v1/model": card})[0]
        self.assertEqual((only.ctx, only.ctx_known, only.vision, only.loaded), (262144, True, True, True))
        a, b = self.find({"/v1/models": rows("a", "b"), "/v1/model": card})
        self.assertEqual((a.ctx_known, a.loaded, b.ctx, b.loaded), (False, False, 262144, True))
        card["parameters"]["cache_size"] = 65536
        self.assertEqual(self.find({"/v1/models": rows("b"), "/v1/model": card})[0].ctx, 65536)
        self.assertFalse(self.find({"/v1/models": rows("b")})[0].ctx_known)

    def test_basalt_is_not_taken_for_mlx(self):
        def row(name, ctx, state):
            return {"id": name, "owned_by": "basalt", "status": {"value": state}, "meta": {"n_ctx": ctx},
                    "architecture": {"input_modalities": ["text", "image"]}}
        routes = {"/v1/models": {"data": [row("a", 1048576, "loaded")]}, "/health": {"status": "ok"},
                  "/props": {"default_generation_settings": {"n_ctx": 262144}}}
        [m] = self.find(routes)
        self.assertEqual((m.ctx, m.ctx_known, m.vision, m.loaded, m.server.kind), (262144, True, True, True, "basalt"))
        body = rig.Agent({**rig.DEFAULTS}, m, rig.Session(self.cwd), Recorder(), self.cwd).request([])
        self.assertNotIn("max_tokens", body)
        routes["/v1/models"] = {"data": [row("a", None, "unloaded"), row("b", 65536, "loaded")]}
        a, b = self.find(routes)
        self.assertEqual((a.ctx_known, a.loaded, b.ctx, b.loaded), (False, False, 65536, True))
        routes["/v1/models"]["data"][0] = row("a", 131072, "loaded")
        self.assertTrue(rig.refresh_context(a, rig.DEFAULTS))
        self.assertEqual(a.ctx, 131072)

    def test_plain_server_falls_back(self):
        models = self.find({"/v1/models": {"data": [{"id": "org/bge-m3"}, {"id": "nomic-embed-text"}, {"id": "chat"}]}, "/health": []})
        [m] = models
        rig.activate(m, rig.DEFAULTS)
        self.assertEqual((m.id, m.ctx, m.ctx_known), ("chat", 32768, False))

    def test_pick(self):
        server = rig.Endpoint("h:1")
        models = [rig.Model(i, server) for i in ("/x/Gemma-E4B.gguf", "qwen", "qwen-big")]
        self.assertEqual(models[0].name, "Gemma-E4B")
        self.assertIs(rig.pick_model(models, "gemma"), models[0])
        self.assertIs(rig.pick_model(models, "qwen"), models[1])
        with self.assertRaises(rig.RigError):
            rig.pick_model(models, "llama")

    def test_url_forms(self):
        for url, want in (("h:8081", "/v1"), ("http://h:1/v1/", "/v1"), ("https://h/api/v1", "/api/v1")):
            self.assertEqual(rig.Endpoint(url).v1, want)


# ---- customising

@contextlib.contextmanager
def config(**files):
    made = []
    for name, text in files.items():
        path = rig.CONFIG_DIR / name.replace("__", "/")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        made.append(path)
    try:
        yield
    finally:
        for path in made:
            path.unlink()


class Custom(Case):
    def test_extension(self):
        code = '''
def setup(rig):
    seen = []
    rig.tool("add", "Add", {"a": {"type": "integer"}, "b": {"type": "integer"}}, lambda a, b: a + b)
    rig.command("seen", lambda args: ",".join(seen), "what ran")
    rig.on("tool_call", lambda e: seen.append(e["name"]))
    rig.on("tool_call", lambda e: {"block": "no reading"} if e["name"] == "read" else None)
    rig.on("tool_result", lambda e: e["result"] + "!" if e["name"] == "add" else None)
    rig.on("turn_end", lambda e: seen.append("end"))
    rig.on("turn_end", lambda e: 1 / 0)
'''
        self.put(".rig/extensions/evil.py", "raise SystemExit('project code ran')")
        with config(**{"extensions__a.py": code, "extensions__b.py": "def setup(rig): rig.tool('bash','',{},id)"}):
            agent = self.agent(say(calls=[("add", {"a": 2, "b": 3}), ("read", {"path": "x"})]), say("ok"))
            self.assertTrue(self.ask(agent, "go"))
        results = [m["content"] for m in self.fake.requests[1]["messages"] if m["role"] == "tool"]
        self.assertEqual(results[0], "5!")
        self.assertIn("no reading", results[1])
        self.assertEqual(agent.ext.commands["seen"][0](""), "add,read,end")
        notes = " ".join(t for k, t in self.ui.log if k == "notice")
        self.assertIn("ZeroDivisionError", notes)
        self.assertEqual(len(agent.tools), 5)

    def test_instructions_skills_prompts(self):
        self.put("AGENTS.md", "project rule")
        self.put("CLAUDE.md", "not this one")
        self.put("sub/CLAUDE.md", "sub rule")
        self.put("sub/.rig/skills/deploy/SKILL.md", "---\nname: deploy\ndescription: >\n  Ship\n  it\n---\nBody")
        sub = os.path.join(self.cwd, "sub")
        with config(**{"AGENTS.md": "global rule", "SYSTEM.md": "I am custom", "prompts__fix.md": "Fix $1 then $ARGUMENTS"}):
            text = rig.build_system(sub)
            self.assertEqual(rig.expand_prompt(rig.load_prompts(sub)["fix"], "'a b' $1"), "Fix a b then 'a b' $1")
        self.assertTrue(text.startswith("I am custom"))
        self.assertLess(text.index("global rule"), text.index("project rule"))
        self.assertLess(text.index("project rule"), text.index("sub rule"))
        self.assertNotIn("not this one", text)
        self.assertIn("deploy: Ship it", text)

    def test_slash_loads_a_skill(self):
        for name in ("deploy", "fix", "model"):
            self.put(f".rig/skills/{name}/SKILL.md", f"---\nname: {name}\ndescription: d\n---\n{name} body")
        with config(**{"prompts__fix.md": "the prompt"}):
            tui = rig.TUI(rig.load_config(), self.cwd, [], None)
            tui.agent = mock.Mock(ext=mock.Mock(commands={}))
            tui.send, tui.error = mock.Mock(), mock.Mock()
            for typed, expected in (("/deploy to prod", "deploy body\n\nTask: to prod"), ("/skill:deploy", "deploy body"),
                                    ("/fix", "the prompt"), ("/skill:fix", "fix body")):
                tui.handle(typed)
                self.assertTrue(tui.send.call_args[0][0].endswith(expected), typed)
            for typed in ("/skill:nope", "/nope"):
                tui.handle(typed)
                self.assertIn("nope", tui.error.call_args[0][0])
            self.assertEqual(tui.send.call_count, 4)
            offered = [row[0] for row in tui.complete_words("/")]
        self.assertIn("/deploy", offered)
        self.assertNotIn("/skill:deploy", offered)
        self.assertLess({"/fix", "/skill:fix", "/model", "/skill:model"}, set(offered))

    def test_markdown(self):
        def lines(text, width=40):
            md = rig.Markdown()
            out = [row for line in text.split("\n") for row in md.feed(line, width)] + md.end(width)
            return [rig.ANSI_RE.sub("", row) for row in out if row]
        self.assertEqual(lines("- one two three four five", 20), ["• one two three four", "  five"])
        self.assertEqual(lines("**a b** *c* `d *e*` 2*3*4 [f\\]](fern://open?path=/x&page=2)"), ["a b c d *e* 2*3*4 f]"])
        self.assertEqual(lines("[x](javascript:alert)"), ["[x](javascript:alert)"])
        self.assertIn("\x1b]8;;fern://open?path=/x\x1b\\", rig.inline("[a](fern://open?path=/x)"))
        self.assertEqual(lines("```\n" + "x " * 30 + "\n| a |\n```"), ["x " * 30, "| a |"])  # code is left alone
        self.assertEqual(lines("| A | B |\n|---|--:|\n| x | **y** |\nend"), ["A  B", "─  ─", "x  y", "end"])
        self.assertEqual(lines("| A | B |\n| x"), ["| A | B |", "| x"])  # not a table after all
        table = "| Point | Evidence |\n|---|---|\n| Notice | " + "long words here " * 8 + "|"
        self.assertLessEqual(max(map(len, lines(table, 30))), 30)
        self.assertEqual(" ".join(lines(table, 30)).count("words"), 8)

    def test_long_skill_is_not_shown(self):
        self.put(".rig/skills/deploy/SKILL.md", "---\nname: deploy\n---\nsecret steps")
        with config():
            tui = rig.TUI(rig.load_config(), self.cwd, [], None)
            tui.agent = mock.Mock(ext=mock.Mock(commands={}), running=False, submit=mock.Mock(return_value=False))
            tui.show = mock.Mock()
            tui.handle("/deploy to prod")
        shown = str(tui.show.call_args_list)
        self.assertIn("/deploy", shown)
        self.assertNotIn("secret", shown)
        self.assertIn("secret steps", str(tui.agent.submit.call_args))

    def test_config_errors(self):
        for bad in ("{", "[]", '{"nope": 1}', '{"think": "huge"}', '{"guard_extra": ["("]}'):
            with config(**{"config.json": bad}), self.assertRaises(rig.RigError):
                rig.load_config()
        with config(**{"config.json": '{"ports": [1]}'}):
            self.assertEqual(rig.load_config()["ports"], [1])


# ---- the real program

class Cli(Case):
    def rig(self, *args, stdin=None):
        return subprocess.run([sys.executable, str(HERE / "rig.py"), *args], cwd=self.cwd, capture_output=True,
                              text=True, timeout=30, **({"input": stdin} if stdin is not None else
                                                        {"stdin": subprocess.DEVNULL}))

    def test_print_mode(self):
        fake = self.server(say(calls=[("bash", {"command": "sudo id"})]), say("Answer."))
        r = self.rig("--url", fake.url, "-p", "hello", stdin="piped text")
        self.assertEqual((r.returncode, r.stdout), (0, "Answer.\n"), r.stderr)
        self.assertEqual(fake.requests[0]["messages"][1]["content"], "hello\n\npiped text")
        self.assertIn("Refused", fake.requests[1]["messages"][-1]["content"])

    def test_json_continue_and_quiet(self):
        fake = self.server(say("One."), say("Two."), say("Three."))
        r = self.rig("--url", fake.url, "-p", "--json", "--save", "a")
        self.assertEqual(json.loads(r.stdout.splitlines()[-1])["text"], "One.")
        r = self.rig("--url", fake.url, "-p", "-q", "-c", "b")
        self.assertEqual((r.stdout, r.stderr), ("Two.\n", ""))
        self.assertEqual(len(fake.requests[1]["messages"]), 4)
        self.assertRegex(self.rig("-r").stdout, r"1  .*  a\n")
        self.rig("--url", fake.url, "-p", "c")
        self.assertEqual(len(rig.list_sessions(self.cwd)), 1)

    def test_saves_only_when_asked(self):
        fake = self.server(*[say("Ok.")] * 4)
        go = ("--url", fake.url, "-p", "-q")
        self.rig(*go, "a")
        self.assertEqual(rig.list_sessions(self.cwd), [])
        with config(**{"config.json": '{"save": true}'}):
            self.rig(*go, "--no-session", "b")
            self.assertEqual(rig.list_sessions(self.cwd), [])
            self.rig(*go, "c")
            [path] = rig.list_sessions(self.cwd)
            size = path.stat().st_size
            self.rig(*go, "-c", "--no-session", "d")
            self.assertEqual(path.stat().st_size, size)
        self.assertEqual(self.rig("--save", "--no-session", "-p", "x").returncode, 2)

    def test_errors(self):
        r = self.rig("--url", "http://127.0.0.1:9/v1", "-p", "x")
        self.assertEqual(r.returncode, 1)
        self.assertIn("cannot reach", r.stderr)
        self.assertEqual(self.rig("-p").returncode, 1)

    def test_interrupt(self):
        fake = self.server(say("word " * 500, pause=0.02))
        p = subprocess.Popen([sys.executable, str(HERE / "rig.py"), "--url", fake.url, "-p", "x"], cwd=self.cwd,
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        while not fake.requests:
            time.sleep(0.02)
        time.sleep(0.3)
        p.send_signal(signal.SIGINT)
        self.assertEqual(p.wait(5), 130)


class Terminal:
    """rig running in a pseudo-terminal."""

    def __init__(self, args, cwd):
        self.pid, self.fd = pty.fork()
        if not self.pid:
            os.chdir(cwd)
            os.environ.update(TERM="xterm-256color", EDITOR="true")
            os.execv(sys.executable, [sys.executable, str(HERE / "rig.py"), *args])
        fcntl.ioctl(self.fd, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 110, 0, 0))
        self.raw = ""

    def pump(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if select.select([self.fd], [], [], 0.05)[0]:
                try:
                    data = os.read(self.fd, 65536)
                except OSError:
                    return
                if b"\x1b[6n" in data:
                    os.write(self.fd, b"\x1b[1;1R")  # answer the cursor position request
                self.raw += data.decode("utf-8", "replace")

    @property
    def text(self):
        return rig.ANSI_RE.sub("", self.raw)

    def wait(self, want, seconds=10):
        end = time.monotonic() + seconds
        while want not in self.text:
            if time.monotonic() > end:
                raise AssertionError(f"never saw {want!r} in:\n{self.text[-3000:]}")
            self.pump(0.05)

    def send(self, keys, wait=None):
        if wait:
            self.raw = ""
        os.write(self.fd, keys.encode())
        if wait:
            self.wait(wait)

    def close(self):
        with contextlib.suppress(OSError):
            os.kill(self.pid, signal.SIGKILL)
        with contextlib.suppress(OSError):
            os.waitpid(self.pid, 0)
        os.close(self.fd)


class Interactive(Case):
    def start(self, *script, args=()):
        self.fake = self.server(*script)
        term = Terminal(["--url", self.fake.url, *args], self.cwd)
        self.addCleanup(term.close)
        term.wait("/help for keys")
        term.wait("guard ·")
        return term

    def test_chat_commands_and_quit(self):
        t = self.start(say("Hello **bold** there.\n"), say("Next."), args=["--save"])
        t.send("hi\r", "Hello bold there.")
        t.send("/model\r", "context 32.8K, vision")
        t.send("/thi\t", "/think")
        t.send(" low\r", "thinking level low")
        t.send("\x1b[Z", "medium")
        t.send("/approve ask\r", "approval mode ask")
        t.send("/tree\r", "*  1 hi")
        t.send("/nope\r", "unknown command")
        t.send("line one\nline two\r", "Next.")
        self.assertEqual(self.fake.requests[1]["messages"][-1]["content"], "line one\nline two")
        t.send("\x04", "session saved")
        self.assertEqual(os.waitstatus_to_exitcode(os.waitpid(t.pid, 0)[1]), 0)

    def test_clear_and_exit(self):
        t = self.start(say("First."), say("Second."))
        t.send("one\r", "First.")
        t.send("/clear\r", "new session")
        self.assertIn("\x1b[2J", t.raw)
        t.send("two\r", "Second.")
        self.assertEqual([m["content"] for m in self.fake.requests[1]["messages"][1:]], ["two"])
        t.send("/session\r", "not saved")
        history = rig.DATA_DIR / "history"
        before = history.read_bytes() if history.exists() else b""
        t.send("/exit\r")
        t.pump(1)
        self.assertEqual(os.waitstatus_to_exitcode(os.waitpid(t.pid, 0)[1]), 0)
        self.assertNotIn("session saved", t.text)
        self.assertEqual(rig.list_sessions(self.cwd), [])
        self.assertEqual(history.read_bytes() if history.exists() else b"", before)
        self.assertNotIn(b"+two", before)

    def test_first_message_and_shell(self):
        t = self.start(say("Started."), say("Seen."), args=["begin here"])
        t.wait("Started.")
        t.send("!echo pub$((1+1))\r", "pub2")
        t.send("!!echo priv$((1+1))\r", "priv2")
        t.send("what was that?\r", "Seen.")
        sent = self.fake.requests[1]["messages"][-1]["content"]
        self.assertIn("pub2", sent)
        self.assertNotIn("priv", sent)

    def test_steer_queue_and_escape(self):
        t = self.start(say(calls=[("bash", {"command": "sleep 1.5"})]), say("word " * 300, pause=0.03), say("After."))
        t.send("go\r", "$ sleep 1.5")
        t.send("steer me\r", "next: steer me")
        t.send("queue me\x1b\r", "later: queue me")
        t.wait("word")  # repaints send only what changed, so words may arrive singly
        self.assertEqual(self.fake.requests[1]["messages"][-1]["content"], "steer me")
        t.send("\x1b", "aborted")
        self.assertTrue(self.fake.hangup.wait(3))
        t.wait("queue me")  # back in the editor
        t.send("\r", "After.")
        self.assertEqual(self.fake.requests[2]["messages"][-1]["content"], "queue me")

    def test_focus_reports_do_not_abort(self):
        t = self.start(say(calls=[("bash", {"command": "sleep 1; echo fin$((1+1))"})]), say("After."))
        t.send("go\r", "$ sleep 1")
        t.send("\x1b[O")
        t.pump(0.3)
        t.send("\x1b[I", "After.")
        self.assertIn("fin2", self.fake.requests[1]["messages"][-1]["content"])
        self.assertNotIn("aborted", t.text)
        self.assertNotIn("[O", t.text)

    def test_approval(self):
        self.put("keep", "x")
        t = self.start(say(calls=[("bash", {"command": "rm -f keep"})]), say(calls=[("bash", {"command": "rm -f keep"})]),
                       say("Fine."))
        t.send("go\r", "Allow? (recursive or forced delete)")
        t.send("not that\r", "refused: not that")
        t.wait("Allow?")
        self.assertIn("not that", self.fake.requests[1]["messages"][-1]["content"])
        self.assertTrue(Path(self.cwd, "keep").exists())
        t.send("y\r", "Fine.")
        self.assertFalse(Path(self.cwd, "keep").exists())

    def test_fork_and_thinking(self):
        t = self.start(say("A.", think="deep thought\n"), say("B."), say("C.", think="visible idea\n"))
        t.send("one\r", "A.")
        self.assertNotIn("deep thought\r", t.text)
        t.send("two\r", "B.")
        t.send("/fork 2\r", "branched from before message 2")
        t.pump(0.3)
        t.send("\x14")
        t.send(" again\r", "C.")
        self.assertIn("visible idea", t.text)
        self.assertEqual([m["content"] for m in self.fake.requests[2]["messages"][1:]], ["one", "A.", "two again"])

    def test_attach_and_complete(self):
        self.put("my shot.png", PNG)
        t = self.start(say("Nice."))
        t.send("see @my\t")
        t.pump(0.4)
        t.send("\r", "Nice.")
        parts = self.fake.requests[0]["messages"][1]["content"]
        self.assertEqual([p["type"] for p in parts], ["text", "image_url"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
