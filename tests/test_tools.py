import pytest

from minidev.config import Config
from minidev.tools import Toolbox, ToolError


@pytest.fixture()
def toolbox(tmp_path):
    return Toolbox(Config(api_key="test", workspace=str(tmp_path)))


def test_write_and_read_file(toolbox):
    out = toolbox.call("write_file", {"path": "hello.txt", "content": "hi\nthere\n"})
    assert "Wrote" in out
    read = toolbox.call("read_file", {"path": "hello.txt"})
    assert "hi" in read and "there" in read


def test_read_file_line_range(toolbox):
    toolbox.call("write_file", {"path": "a.txt", "content": "l1\nl2\nl3\nl4\n"})
    read = toolbox.call("read_file", {"path": "a.txt", "start_line": 2, "end_line": 3})
    assert "l2" in read and "l3" in read
    assert "l1" not in read and "l4" not in read


def test_write_creates_parent_dirs(toolbox):
    toolbox.call("write_file", {"path": "pkg/mod.py", "content": "x = 1\n"})
    assert "x = 1" in toolbox.call("read_file", {"path": "pkg/mod.py"})


def test_edit_file_unique(toolbox):
    toolbox.call("write_file", {"path": "f.py", "content": "value = 1\n"})
    toolbox.call("edit_file", {"path": "f.py", "old_string": "value = 1", "new_string": "value = 2"})
    assert "value = 2" in toolbox.call("read_file", {"path": "f.py"})


def test_edit_file_missing_string(toolbox):
    toolbox.call("write_file", {"path": "f.py", "content": "a = 1\n"})
    with pytest.raises(ToolError, match="not found"):
        toolbox.call("edit_file", {"path": "f.py", "old_string": "nope", "new_string": "x"})


def test_edit_file_ambiguous(toolbox):
    toolbox.call("write_file", {"path": "f.py", "content": "x\nx\n"})
    with pytest.raises(ToolError, match="not unique"):
        toolbox.call("edit_file", {"path": "f.py", "old_string": "x", "new_string": "y"})


def test_list_dir(toolbox):
    toolbox.call("write_file", {"path": "a.txt", "content": "1"})
    toolbox.call("write_file", {"path": "sub/b.txt", "content": "2"})
    listing = toolbox.call("list_dir", {"path": "."})
    assert "a.txt" in listing
    assert "sub/" in listing


def test_run_shell(toolbox):
    out = toolbox.call("run_shell", {"command": "echo hello"})
    assert "hello" in out
    assert "exit_code: 0" in out


def test_run_shell_nonzero(toolbox):
    out = toolbox.call("run_shell", {"command": "exit 3"})
    assert "exit_code: 3" in out


def test_path_escape_refused(toolbox):
    with pytest.raises(ToolError, match="escapes the workspace"):
        toolbox.call("read_file", {"path": "../../etc/passwd"})


def test_unknown_tool(toolbox):
    with pytest.raises(ToolError, match="unknown tool"):
        toolbox.call("does_not_exist", {})


def test_finish_sets_state(toolbox):
    toolbox.call("finish", {"summary": "all done"})
    assert toolbox.finished is True
    assert toolbox.result == "all done"


def test_require_approval_blocks_shell(tmp_path):
    tb = Toolbox(Config(api_key="test", workspace=str(tmp_path), require_approval=True))
    with pytest.raises(ToolError, match="requires approval"):
        tb.call("run_shell", {"command": "echo hi"})


def test_specs_include_all_tools(toolbox):
    names = {spec["function"]["name"] for spec in toolbox.specs()}
    assert names == {"list_dir", "read_file", "write_file", "edit_file", "run_shell", "finish"}
