"""UMT's BERT convention: a single caption has CLS, but no trailing SEP."""

from transformers import BertTokenizer


class UMTTokenizer(BertTokenizer):
    def build_inputs_with_special_tokens(self, token_ids_0, token_ids_1=None):
        if token_ids_1 is None:
            return [self.cls_token_id] + token_ids_0
        return super().build_inputs_with_special_tokens(token_ids_0, token_ids_1)

    def create_token_type_ids_from_sequences(self, token_ids_0, token_ids_1=None):
        if token_ids_1 is None:
            return [0] * (len(token_ids_0) + 1)
        return super().create_token_type_ids_from_sequences(token_ids_0, token_ids_1)

    def get_special_tokens_mask(self, token_ids_0, token_ids_1=None, already_has_special_tokens=False):
        if token_ids_1 is None and not already_has_special_tokens:
            return [1] + [0] * len(token_ids_0)
        return super().get_special_tokens_mask(token_ids_0, token_ids_1, already_has_special_tokens)
