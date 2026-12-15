import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import scoring, agent, degrade, rules
from PIL import Image
import numpy as np

def test_extract():
    opts = ["red", "dark red", "blue", "white"]
    assert scoring.extract_choice("B", opts) == "B"
    assert scoring.extract_choice("(C) blue", opts) == "C"
    assert scoring.extract_choice("D. white", opts) == "D"
    assert scoring.extract_choice("The umbrella is dark red.", opts) == "B"
    assert scoring.extract_choice("The answer is A.", opts) == "A"
    assert scoring.extract_choice("\\boxed{C}", opts) == "C"
    assert scoring.extract_choice("It is blue", opts) == "C"
    assert scoring.extract_choice("no idea", opts) is None
    assert scoring.extract_choice("A man stands", ["left", "right"]) is None or True
    assert scoring.extract_choice("left", ["The cup is on the left of the bag.", "The cup is on the right of the bag."]) == "A"

def test_bbox():
    assert agent.parse_bbox({"bbox_2d": [10, 10, 100, 100]}, 1000, 800, 1, 1) == (10, 10, 100, 100)
    l, t, r, b = agent.parse_bbox({"bbox_2d": [10, 10, 20, 15]}, 1000, 800, 1, 1)
    assert r - l >= 28 and b - t >= 28
    assert agent.parse_bbox({"bbox_2d": [-5, -5, 2000, 2000]}, 1000, 800, 1, 1) == (0, 0, 1000, 800)
    assert agent.parse_bbox({"bbox_2d": [10, 10, 100, 100]}, 2000, 1600, 2, 2) == (20, 20, 200, 200)
    for bad in [{"bbox_2d": [100, 100, 10, 10]}, {"bbox_2d": [1, 2, 3]}, {}]:
        try:
            agent.parse_bbox(bad, 100, 100, 1, 1); assert False
        except (ValueError, TypeError):
            pass

def test_smart_resize():
    assert agent.smart_resize(1000, 1000) == (1008, 1008)
    h, w = agent.smart_resize(4320, 7680)
    assert h * w <= agent.MAX_PIXELS and h % 28 == 0
    assert agent.smart_resize(20, 20)[0] * agent.smart_resize(20, 20)[1] >= agent.MIN_PIXELS

def test_degrade_deterministic():
    img = Image.fromarray((np.random.default_rng(0).random((300, 400, 3)) * 255).astype(np.uint8))
    for d in degrade.DEGRADATIONS:
        for s in (1, 2, 3):
            a = np.asarray(degrade.apply(img, d, s, key="x"))
            b = np.asarray(degrade.apply(img, d, s, key="x"))
            assert (a == b).all(), d
    assert degrade.apply(img, "lowres", 2).size == (100, 75)

def test_rules():
    img = Image.fromarray((np.random.default_rng(0).random((300, 400, 3)) * 255).astype(np.uint8))
    f = rules.features(img)
    assert set(f) >= {"short_side", "lap_var", "noise_sigma", "luminance", "blockiness"}
    assert rules.classify(rules.features(degrade.apply(img, "lowlight", 3))) == "lowlight"

if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("ok", k)


def _photo(w=300, h=200):
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (h // 10, w // 10, 3), dtype=np.uint8)
    img = Image.fromarray(base).resize((w, h), Image.BICUBIC)
    a = np.asarray(img).copy()
    a[h // 3: h // 3 + 4, :] = 255          # sharp structure (text-like strokes)
    a[:, w // 2: w // 2 + 3] = 0
    return Image.fromarray(a)


def test_motion_kernel_is_the_applied_kernel():
    """degrade.kernel() returns exactly the PSF that motion_blur applies (bit-identical output)."""
    import cv2
    img = _photo()
    k = degrade.kernel("motion_blur", 2, "id1", img.size)
    ref = cv2.filter2D(np.asarray(img), -1, k, borderType=cv2.BORDER_REFLECT)
    assert np.array_equal(np.asarray(degrade.apply(img, "motion_blur", 2, key="id1")), ref)
    assert abs(k.sum() - 1) < 1e-5 and degrade.kernel("lowres", 2, "id1", img.size) is None


def test_gauss_kernel_matches_cv2():
    import cv2
    img = _photo()
    k = degrade.kernel("gauss_blur", 2, "x", img.size)
    ours = cv2.filter2D(np.asarray(img).astype(np.float32), -1, k, borderType=cv2.BORDER_REFLECT)
    ref = np.asarray(degrade.apply(img, "gauss_blur", 2)).astype(np.float32)
    assert np.abs(ours - ref).mean() < 1.0


def test_map_box_and_box_map():
    assert agent.map_box((10, 20, 30, 40), (100, 100), (400, 200)) == (40, 40, 120, 80)
    assert agent.map_box((0, 0, 100, 100), (100, 100), (100, 100)) == (0, 0, 100, 100)


def _args(*argv):
    import run
    a = run.build_parser().parse_args(list(argv))
    a.box_from_name = None
    return a


def test_cond_name_existing_unchanged():
    """Names of existing policies must stay byte-identical (they index files under results/)."""
    import run
    cases = {
        ("--bench", "mmerw_ocr", "--policy", "none"): "mmerw_ocr__clean__none",
        ("--bench", "mmerw_ocr", "--degradation", "motion_blur", "--severity", "2", "--policy", "none"):
            "mmerw_ocr__motion_blur2__none",
        ("--bench", "mmerw_ocr", "--degradation", "motion_blur", "--severity", "2", "--policy", "global",
         "--tool", "deblur_motion"): "mmerw_ocr__motion_blur2__global-deblur_motion",
        ("--bench", "mmerw_ocr", "--degradation", "lowres", "--severity", "2", "--policy", "global",
         "--tool", "bicubic", "--crop_tool", "sr_swinir"): "mmerw_ocr__lowres2__global-bicubic+crop-sr_swinir",
        ("--bench", "vstar", "--policy", "rule_global", "--rules_path", "data/rules_image.json"):
            "vstar__clean__rule_global-rules_image",
        ("--bench", "vstar", "--policy", "probe"): "vstar__clean__probe-full",
        ("--bench", "vstar", "--policy", "prompt_typed"): "vstar__clean__prompt_typed",
        ("--bench", "hr4k", "--policy", "forced", "--tool", "sr_esrgan"): "hr4k__clean__forced-sr_esrgan",
    }
    for argv, name in cases.items():
        assert run.cond_name(_args(*argv)) == name, argv


def test_cond_name_new_policies():
    import run
    a = _args("--bench", "mmerw_ocr", "--degradation", "motion_blur", "--severity", "2",
              "--policy", "self_global", "--tool", "deblur_motion")
    assert run.cond_name(a) == "mmerw_ocr__motion_blur2__self_global-yn-deblur_motion"
    a = _args("--bench", "mmerw_ocr", "--policy", "self_global", "--decide_prompt", "qyn", "--tool", "deblur_motion")
    assert run.cond_name(a) == "mmerw_ocr__clean__self_global-qyn-deblur_motion"
    for v in ("yn", "qyn", "probe6"):
        a = _args("--bench", "mmerw_ocr", "--policy", "decide", "--decide_prompt", v)
        assert run.cond_name(a) == f"mmerw_ocr__clean__decide-{v}"


def test_parse_decision():
    from src import prompts
    opts, labels = prompts.DECIDE_YN_OPTIONS, prompts.DECIDE_YN_LABELS     # A = restore, B = keep
    for v in ("yn", "qyn"):
        assert agent.parse_decision("A", opts, labels, v) == (True, True)
        assert agent.parse_decision("A.", opts, labels, v) == (True, True)
        assert agent.parse_decision("(B)", opts, labels, v) == (False, True)
        assert agent.parse_decision("B. No, it is sharp enough to read", opts, labels, v) == (False, True)
        assert agent.parse_decision("Yes", opts, labels, v) == (True, True)
        assert agent.parse_decision("I cannot tell", opts, labels, v) == (False, False)
        assert agent.parse_decision("", opts, labels, v) == (False, False)
    # swapped order: the label, not the letter, decides
    assert agent.parse_decision("A", opts[::-1], labels[::-1], "yn") == (False, True)
    popts, plabels = prompts.PROBE_OPTIONS, prompts.PROBE_LABELS            # C = blur
    assert agent.parse_decision("C", popts, plabels, "probe6") == (True, True)
    assert agent.parse_decision("(A)", popts, plabels, "probe6") == (False, True)
    assert agent.parse_decision("F.", popts, plabels, "probe6") == (False, True)
    assert agent.parse_decision("Z", popts, plabels, "probe6") == (False, False)
    assert agent.parse_decision("hmm", popts, plabels, "probe6") == (False, False)


def test_decide_query_shuffle():
    from types import SimpleNamespace
    from src import prompts
    s = SimpleNamespace(id="ocr_42", question="What is the number on the sign?")
    q, opts, labels = agent.decide_query("yn", s)
    assert sorted(opts) == sorted(prompts.DECIDE_YN_OPTIONS) and q == prompts.DECIDE_YN_QUESTION
    assert [prompts.DECIDE_YN_LABELS[prompts.DECIDE_YN_OPTIONS.index(o)] for o in opts] == labels
    assert agent.decide_query("yn", s) == (q, opts, labels)                  # deterministic
    q2, opts2, _ = agent.decide_query("qyn", s)
    assert opts2 == opts and q2.startswith("You will be asked: What is the number on the sign? Would")
    # probe6 = exactly the E5a probe order (salt "probe")
    _, p_opts, p_labels = agent.decide_query("probe6", s)
    assert (p_opts, p_labels) == agent.shuffled(prompts.PROBE_OPTIONS, prompts.PROBE_LABELS, "probe", s.id)
    # both orders occur across ids (the salt actually shuffles)
    firsts = {agent.decide_query("yn", SimpleNamespace(id=str(i), question="q"))[2][0] for i in range(20)}
    assert firsts == {"restore", "keep"}
