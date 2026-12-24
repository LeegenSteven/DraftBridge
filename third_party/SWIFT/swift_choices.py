# get_choices_list from hemingkx/SWIFT, model/swift/utils.py, revision 88caed753c601a718c8ac39bb48c52fd6ef62025.
# The function is unchanged. License: third_party/SWIFT/LICENSE (Apache 2.0).


def get_choices_list(prob_list, logits_processor=None):
    """
    Generate tree choices list based on the provided confidence.

    Parameters:
    - prob_list (list): List of probabilities.
    - logits_processor (LogitsProcessorList): Processor to use for sampling.

    Returns:
    - list: A nested list containing choices based on the probabilities.
    """
    choices_list = []
    if logits_processor is not None:
        candidate_set = [1, 3, 5, 10]
    else:
        candidate_set = [3, 5, 8, 10]
    for idx, item in enumerate(prob_list):
        if item > 0.95:
            candidate_num = candidate_set[0]
        elif item > 0.8:
            candidate_num = candidate_set[1]
        elif item > 0.5:
            candidate_num = candidate_set[2]
        else:
            candidate_num = candidate_set[3]
        choices_list.extend([[0]*idx + [i] for i in range(candidate_num)])
    return choices_list
