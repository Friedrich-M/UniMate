"""Labels of a rig with joints stacked on one point.

Joints within 0.5% of the rig's extent are merged, the reduced skeleton is labelled and each
label is copied back to every merged joint. Skeletons are written by hand as (parent, position);
Y is up, the body lies along X, so the lateral axis is Z.
"""

from data_process.joint_annotation.skeleton_parse import parse_labels


def _body(stack_pelvis):
    """A quadruped: hips, spine to the head, two hind and two front legs. With stack_pelvis
    each hind leg hangs from its own joint standing on the hips (a pelvis pivot per leg)."""
    parents, rest = [], []

    def add(parent, pos):
        parents.append(parent)
        rest.append(pos)
        return len(parents) - 1

    def chain(parent, pts):
        out = []
        for p in pts:
            parent = add(parent, p)
            out.append(parent)
        return out

    hips = add(-1, (0.0, 1.0, 0.0))
    spine = chain(hips, [(0.5, 1.05, 0.0), (1.0, 1.05, 0.0)])
    head = chain(spine[-1], [(1.3, 1.3, 0.0), (1.5, 1.55, 0.0)])
    hind = {}
    for side, z in (("left", -0.15), ("right", 0.15)):
        top = add(hips, (0.0, 1.0, 0.0)) if stack_pelvis else hips
        hind[side] = chain(top, [(0.0, 0.95, z), (-0.05, 0.5, z), (0.0, 0.2, z), (0.1, 0.0, z)])
    front = {side: chain(spine[-1], [(1.0, 0.95, z), (0.95, 0.5, z), (1.0, 0.2, z), (1.1, 0.0, z)])
             for side, z in (("left", -0.15), ("right", 0.15))}
    return parents, rest, {"hips": hips, "head": head, "hind": hind, "front": front}


def test_a_skeleton_with_no_stacked_joints_is_labelled_as_before():
    parents, rest, ids = _body(stack_pelvis=False)
    labels = parse_labels(parents, rest)
    assert labels[ids["hips"]] == "Hips"
    assert labels[ids["head"][-1]] == "Head"
    assert {labels[j].split()[-1] for side in ids["hind"].values() for j in side} >= {"Thigh", "Shin", "Foot"}


def test_stacked_pelvis_joints_do_not_change_the_labels_of_the_rest():
    plain_parents, plain_rest, plain = _body(stack_pelvis=False)
    stacked_parents, stacked_rest, stacked = _body(stack_pelvis=True)
    plain_labels = parse_labels(plain_parents, plain_rest)
    labels = parse_labels(stacked_parents, stacked_rest)
    assert labels[stacked["hips"]] == "Hips"
    assert labels[stacked["head"][-1]] == "Head"
    for kind in ("hind", "front"):
        for side in ("left", "right"):
            got = [labels[j] for j in stacked[kind][side] if j not in (stacked["hips"],)]
            want = [plain_labels[j] for j in plain[kind][side]]
            assert got[-len(want):] == want, (kind, side, got, want)


def test_a_stacked_joint_gets_the_label_of_the_joint_it_stands_on():
    parents, rest, ids = _body(stack_pelvis=True)
    labels = parse_labels(parents, rest)
    pelvis = [j for j in range(len(parents)) if parents[j] == ids["hips"] and rest[j] == rest[ids["hips"]]]
    assert len(pelvis) == 2
    assert all(labels[j] == labels[ids["hips"]] == "Hips" for j in pelvis)


def test_stacked_joints_within_half_a_percent_of_the_extent_merge_and_farther_ones_do_not():
    parents, rest, ids = _body(stack_pelvis=True)
    extent = max(max(p[a] for p in rest) - min(p[a] for p in rest) for a in range(3))
    near = [list(p) for p in rest]
    far = [list(p) for p in rest]
    for j in range(len(parents)):
        if parents[j] == ids["hips"] and rest[j] == rest[ids["hips"]]:
            near[j][0] += 0.004 * extent
            far[j][0] += 0.05 * extent
    assert parse_labels(parents, near)[ids["hips"]] == "Hips"
    assert parse_labels(parents, near) == parse_labels(parents, rest)
    assert parse_labels(parents, far) != parse_labels(parents, rest)
