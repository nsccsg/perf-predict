import itertools


def generate_labels_vasp():
    perm_keys = [
        "is_gpu",
        "is_spin_polarized",
        "has_soc",
        "is_hybrid",
    ]

    combis = itertools.product([0, 1], repeat=len(perm_keys))

    perms = []
    for combi in combis:
        new_label = {}

        for key, value in zip(perm_keys, combi, strict=True):
            new_label[key] = value

        perms.append(new_label)
    return perms


def generate_labels_qe():
    """Generates combinations of calculation modes for QE model grouping."""
    perm_keys = [
        "is_gpu",
        "is_spin_polarized",
        "has_soc",
        "is_hybrid",
    ]

    combis = itertools.product([0, 1], repeat=len(perm_keys))

    perms = []
    for combi in combis:
        new_label = {}

        for key, value in zip(perm_keys, combi, strict=True):
            new_label[key] = value

        perms.append(new_label)

    return perms


def get_modelname_vasp(feats, is_gpu):
    if is_gpu == 0:
        device = "CPU"
    elif is_gpu == 1:
        device = "GPU"
    else:
        raise Exception("ERROR: wrong value for is_gpu.")

    model_filename = f"vasp_{device}"
    if feats["is_spin_polarized"] == 1:
        model_filename += "_ispin"
    if feats["has_soc"] == 1:
        model_filename += "_soc"
    if feats["is_hybrid"] == 1:
        model_filename += "_hybrid"
    model_filename += ".skops"
    return model_filename


def get_modelname_qe(feats, is_gpu):
    """Generates the model filename for QE."""
    if is_gpu == 0:
        device = "CPU"
    elif is_gpu == 1:
        device = "GPU"
    else:
        raise Exception("ERROR: wrong value for is_gpu.")

    model_filename = f"qe_{device}"
    if feats["is_spin_polarized"] == 1:
        model_filename += "_ispin"
    if feats["has_soc"] == 1:
        model_filename += "_soc"
    if feats["is_hybrid"] == 1:
        model_filename += "_hybrid"
    model_filename += ".skops"
    return model_filename


def get_vasp_algo(algo):
    algo_dict = {
        "NORMAL": 1,
        "FAST": 2,
        "VERYFAST": 3,
        "ALL": 4,
        "DAMPED": 5,
        "EXACT": 6,
        "SUBROT": 7,
        "EIGENVAL": 8,
        "NONE": 9,
    }

    return algo_dict[algo]
