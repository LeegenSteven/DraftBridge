"""DraftTreeDecoding. Native suffix indexing is required for model execution."""

def __getattr__(name):
    if name == 'DraftTreeDecoder':
        from .decoder import DraftTreeDecoder
        return DraftTreeDecoder
    raise AttributeError(name)

