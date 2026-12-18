"""``x-forge-skill repos``: known repositories from the docs, and clones an agent asks for."""

from __future__ import annotations

import subprocess

import pytest

from x_forge.skills import repos


def git(*argv, cwd=None):
    return subprocess.run(["git", *argv], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout.strip()  # fmt: skip


@pytest.fixture
def upstream(tmp_path, monkeypatch):
    """A repository with commits a (with a file named v1.0), b on main, and o on no branch,
    served to clones by any commit's id."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    git("config", "--global", "user.email", "t@t")
    git("config", "--global", "user.name", "t")
    git("config", "--global", "protocol.file.allow", "always")
    up = tmp_path / "up" / "kern"
    git("init", "-q", "-b", "main", str(up))
    (up / "v1.0").write_text("a\n")
    git("add", "v1.0", cwd=up)
    git("commit", "-q", "-m", "a", cwd=up)
    a = git("rev-parse", "HEAD", cwd=up)
    git("commit", "-q", "--allow-empty", "-m", "b", cwd=up)
    b = git("rev-parse", "HEAD", cwd=up)
    git("checkout", "-q", "-b", "tmp", cwd=up)
    git("commit", "-q", "--allow-empty", "-m", "o", cwd=up)
    o = git("rev-parse", "HEAD", cwd=up)
    git("checkout", "-q", "main", cwd=up)
    git("branch", "-q", "-D", "tmp", cwd=up)
    git("config", "uploadpack.allowAnySHA1InWant", "true", cwd=up)
    return {"url": str(up), "a": a, "b": b, "o": o, "repos": tmp_path / "repos"}


def test_known_reads_the_docs_tables_whatever_the_case():
    assert [r["name"] for r in repos.known("vllm")][:2] == ["vllm-xpu-kernels", "vllm"]
    assert repos.known("vllm")[0]["url"] == "https://github.com/vllm-project/vllm-xpu-kernels"
    assert "sgl-kernel-xpu" in [r["name"] for r in repos.known("SGLang")]
    assert "vllm-omni" in [r["name"] for r in repos.known("vllm-omni")]
    assert repos.known("no-such-framework") == []


def test_clone_default_branch_and_at_a_ref(upstream):
    got = repos.clone(upstream["url"], upstream["repos"])
    assert got["commit"] == upstream["b"] and got["name"] == "kern"
    got = repos.clone(upstream["url"], upstream["repos"], upstream["a"], name="k2")
    assert got["commit"] == upstream["a"]


def test_a_commit_on_no_branch_is_fetched_and_can_be_asked_for_again(upstream):
    for _ in range(2):  # the second: a clean clone at it, not a patch
        got = repos.clone(upstream["url"], upstream["repos"], upstream["o"])
        assert got["commit"] == upstream["o"]
    assert repos.clone(upstream["url"], upstream["repos"], upstream["a"])["commit"] == upstream["a"]


def test_a_branch_is_taken_as_origin_has_it_now(upstream):
    repos.clone(upstream["url"], upstream["repos"])
    git("commit", "-q", "--allow-empty", "-m", "c", cwd=upstream["url"])
    newest = git("rev-parse", "HEAD", cwd=upstream["url"])
    assert repos.clone(upstream["url"], upstream["repos"], "main")["commit"] == newest


def test_a_ref_that_is_a_file_name_moves_nothing(upstream):
    repos.clone(upstream["url"], upstream["repos"])
    with pytest.raises(RuntimeError, match=r"cannot check out v1\.0"):
        repos.clone(upstream["url"], upstream["repos"], "v1.0")
    assert git("rev-parse", "HEAD", cwd=upstream["repos"] / "kern") == upstream["b"]


def test_a_failed_ref_on_a_new_clone_leaves_nothing(upstream):
    with pytest.raises(RuntimeError):
        repos.clone(upstream["url"], upstream["repos"], "no-such-ref")
    assert not (upstream["repos"] / "kern").exists()


@pytest.mark.parametrize("committed", [False, True])
def test_a_patch_is_never_moved_away_from(upstream, committed):
    repos.clone(upstream["url"], upstream["repos"], upstream["o"])
    clone = upstream["repos"] / "kern"
    (clone / "v1.0").write_text("patched\n")
    if committed:
        git("checkout", "-q", "-b", "x-forge/arch", cwd=clone)
        git("commit", "-q", "-am", "patch", cwd=clone)
    with pytest.raises(RuntimeError, match="local changes"):
        repos.clone(upstream["url"], upstream["repos"], upstream["a"])


@pytest.mark.parametrize("name", ["../out", "/tmp/abs", "..", "."])
def test_a_name_must_stay_under_repos(upstream, name):
    with pytest.raises(RuntimeError, match="single path component"):
        repos.clone(upstream["url"], upstream["repos"], name=name)


def test_options_are_never_passed_as_url_or_ref(upstream, tmp_path):
    with pytest.raises(RuntimeError, match="may not start with"):
        repos.clone(upstream["url"], upstream["repos"], f"--upload-pack=touch {tmp_path}/x")
    assert not (tmp_path / "x").exists()


def test_a_destination_that_is_not_its_own_clone_is_refused(upstream, tmp_path):
    repos.clone(upstream["url"], upstream["repos"])
    inside = upstream["repos"] / "kern" / "sub"  # a plain directory of a matching checkout
    inside.mkdir()
    with pytest.raises(RuntimeError, match="not a git clone of its own"):
        repos.clone(upstream["url"], upstream["repos"] / "kern", upstream["a"], name="sub")
    (upstream["repos"] / "file").write_text("")
    with pytest.raises(RuntimeError, match="not a git clone of its own"):
        repos.clone(upstream["url"], upstream["repos"], name="file")
    assert git("rev-parse", "HEAD", cwd=upstream["repos"] / "kern") == upstream["b"]


def test_another_repository_under_the_name_is_a_clash(upstream, tmp_path):
    other = tmp_path / "up" / "KERN"  # differs by case only: another repository
    git("init", "-q", str(other))
    git("commit", "-q", "--allow-empty", "-m", "x", cwd=other)
    repos.clone(str(other), upstream["repos"], name="kern")
    with pytest.raises(RuntimeError, match="is not a clone of"):
        repos.clone(upstream["url"], upstream["repos"], upstream["a"])


@pytest.mark.parametrize("a, b", [
    ("git@github.com:Org/X.git", "https://github.com/org/x"),
    ("ssh://git@github.com/org/x/", "https://github.com/org/x.git"),
    ("github.com:org/x", "https://github.com/org/x"),
])  # fmt: skip
def test_one_remote_however_written(a, b):
    assert repos._where(a) == repos._where(b)


def test_local_paths_keep_their_case_and_git_suffix():
    assert repos._where("/w/A/kernel") != repos._where("/w/a/kernel")
    assert repos._where("/w/a/kernel.git") != repos._where("/w/a/kernel")
