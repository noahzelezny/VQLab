"""The GUI snapshot script's path scrub: local absolute paths become basenames."""
import importlib.util
import pathlib

import pytest

import vqlab
from vqlab.util.fs import MOUNT_ROOTS

USERS = "/Users"  # macOS home root, one of fs.ABS_PATH_ROOTS
VOL = f"{MOUNT_ROOTS[0]}/Store One"          # a configured volume with a space
VOL2 = f"{MOUNT_ROOTS[0]}/Store Two"         # a second one
ROOT = f"{VOL}/vqlab-scratch"                # a configured root on it
HOME = f"{USERS}/alice"
_SCRIPT = pathlib.Path(vqlab.__file__).parent / "agents/gui_static/bench/make_jobs_snapshot.py"


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("make_jobs_snapshot", _SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture
def scrub(mod):
    roots = [pathlib.Path(r) for r in (ROOT, VOL, VOL2, HOME)]
    return lambda text, rs=roots: mod.scrub(text, list(rs))


def test_mnt_and_home_paths_become_basenames(scrub):
    assert scrub("read /mnt/store/run/a.json failed", []) == "read a.json failed"
    assert scrub("in /home/u/vqlab/b.log", []) == "in b.log"
    assert scrub("at /private/var/x/e.json", []) == "at e.json"


def test_relative_paths_urls_and_placeholders_are_left_alone(scrub):
    for text in ("x/tmp/a/b", "out/media/x/y", "see https://h.example/home/a/b",
                 f"https://example.com{HOME}/x/y", "<scratch>/F1/cache/x.json",
                 "${SCRATCH}/F1/cache/x.json", f"step 3{HOME}/x/y"):
        assert scrub(text) == text


def test_nested_roots_file_urls_hosts_and_flag_values(scrub):
    assert scrub(f"open /System{MOUNT_ROOTS[0]}/Data{USERS}/bob/p/a.json", []) == "open a.json"
    assert scrub(f"file://{USERS}/bob/p/a.json", []) == "a.json"
    assert scrub("in /var/home/bob/x/y", []) == "in y"
    assert scrub(f"-o{USERS}/bob/x/y", []) == "-oy"
    assert scrub(f"rsync box:{USERS}/bob/x/y.bin", []) == "rsync box:y.bin"
    assert scrub(f"from /backup{USERS}/bob/x/y", []) == "from y"


def test_bare_roots_get_a_stand_in(scrub):
    assert scrub(f"scratch {ROOT} has 14 GiB free") == "scratch vqlab-scratch has 14 GiB free"
    assert scrub(f"REFUSED: {ROOT} is not mounted") == "REFUSED: vqlab-scratch is not mounted"
    assert scrub(f"cd {ROOT} && ls") == "cd vqlab-scratch && ls"
    assert scrub(f"mount {VOL2} first") == "mount <volume> first"


def test_paths_on_a_spaced_volume_outside_the_roots(scrub):
    assert (scrub(f"loading {VOL}/Mlx_Models/hub/m/snapshots/abc/model.safetensors")
            == "loading model.safetensors")
    out = scrub(f"--artifact {VOL2}/Models/owner--M --n 3")
    assert out == "--artifact owner--M --n 3"


def test_multi_path_lines_keep_the_text_between(scrub):
    line = (f"kl-ladder --cache {ROOT}/F1/cache --rung a=runs/x/y.json "
            "--ctx 12288 --out res/z.json")
    assert scrub(line) == ("kl-ladder --cache cache --rung a=runs/x/y.json "
                           "--ctx 12288 --out res/z.json")
    assert scrub(f"cp {HOME}/a/b {HOME}/c/d") == "cp b d"
    assert scrub(f"PYTHONPATH={HOME}/a/src:{HOME}/b/bin") == "PYTHONPATH=src:bin"
    assert scrub("PYTHONPATH=/home/u/a/src:/mnt/v/b/bin", []) == "PYTHONPATH=src:bin"
    assert scrub(f"{ROOT}/m: 3.2 bpw, 12/60 layers VQ") == "m: 3.2 bpw, 12/60 layers VQ"
    assert scrub(f"{HOME}/a/b 50% 3/4 done") == "b 50% 3/4 done"
    assert scrub(f"a={HOME}/x/y,b=/home/u/z/w;c") == "a=y,b=w;c"


def test_a_short_root_touches_only_its_own_paths(mod):
    roots = [pathlib.Path("/data")]
    for text in ("src/vqlab/data/x/y.py", "https://huggingface.co/data/x/y",
                 "/database/x"):
        assert mod.scrub(text, roots) == text
    assert mod.scrub("read /data/x/y.json", roots) == "read y.json"


def test_quoted_paths_with_spaces_keep_their_quotes(scrub):
    assert scrub(f'open "{USERS}/bob/My Runs/a b.json"', []) == 'open "a b.json"'


def test_a_spaced_folder_under_home_loses_the_home_prefix(scrub):
    # an unquoted path ends at a space, so the tail past it stays as text;
    # what identifies the machine (the home prefix) is gone
    assert (scrub(f"cache {HOME}/Library/Application Support/app/c.db")
            == "cache Application Support/app/c.db")
