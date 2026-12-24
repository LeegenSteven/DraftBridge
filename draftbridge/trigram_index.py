"""Exact lookup in the prompt and the committed output through complete 3-gram postings.

Every position of a 3-gram is kept, so the counts of longer queries and the order of their first
occurrences are exact.
"""
from time import perf_counter
from model.ngram_dflash_ablation.source_index import SourceBridgeIndex,SourceIndexLookup,IndexedOccurrence
from model.ngram_dflash_ablation.types import SourceSpan,SegmentedSourceSpan,SegmentedTokenView,normalize_token_ids

class ExactTrigramIndex(SourceBridgeIndex):
    __slots__=('_prompt_ids','_committed_output','_postings','_source_id')
    def __init__(self,source_spans,*,ngram_sizes,max_occurrences_per_query):
        spans=tuple(source_spans)
        if len(spans)!=1 or not isinstance(spans[0],SourceSpan) or not isinstance(spans[0].token_ids,tuple):
            raise ValueError('One immutable full prompt required')
        if isinstance(max_occurrences_per_query,bool) or not isinstance(max_occurrences_per_query,int) or max_occurrences_per_query<1:
            raise ValueError('Invalid retention capacity')
        sizes=tuple(ngram_sizes)
        if not sizes or any(isinstance(n,bool) or not isinstance(n,int) or n<3 for n in sizes):raise ValueError('Widths>=3 required')
        self.ngram_sizes=tuple(sorted(set(sizes),reverse=True));self._ngram_size_set=frozenset(sizes)
        self.max_occurrences_per_query=max_occurrences_per_query
        self._source_id=spans[0].source_id;self._prompt_ids=spans[0].token_ids;self._committed_output=[]
        self._postings={};self._occurrences={};self._total_counts={}
        for i in range(len(self._prompt_ids)-2):self._postings.setdefault(self._prompt_ids[i:i+3],[]).append(i)
        self.source_spans=(self._snapshot(),)
    def _snapshot(self):
        return SegmentedSourceSpan(self._source_id,SegmentedTokenView(self._prompt_ids,self._committed_output,len(self._committed_output)))
    def lookup(self,query,*,max_occurrences=None):
        q=normalize_token_ids(query,name='query')
        if len(q) not in self._ngram_size_set:raise ValueError('Query width not configured')
        limit=self.max_occurrences_per_query if max_occurrences is None else max_occurrences
        if isinstance(limit,bool) or not isinstance(limit,int) or not 1<=limit<=self.max_occurrences_per_query:raise ValueError('Invalid occurrence limit')
        positions=self._postings.get(q[:3],())
        if len(q)==3:
            retained=positions[:limit];total=len(positions)
        else:
            retained=[];total=0;tokens=self.source_spans[0].token_ids
            for pos in positions:
                if pos+len(q)<=len(tokens) and tokens[pos:pos+len(q)]==q:
                    total+=1
                    if len(retained)<limit:retained.append(pos)
        return SourceIndexLookup(q,tuple(IndexedOccurrence(0,p) for p in retained),total)
    def append_to_last_span(self,committed_token_ids):
        committed=normalize_token_ids(committed_token_ids,name='committed_token_ids')
        if not committed:return {'source_snapshot_copy_seconds':0.,'source_index_update_seconds':0.}
        phase=perf_counter();old=len(self._prompt_ids)+len(self._committed_output)
        self._committed_output.extend(committed);self.source_spans=(self._snapshot(),)
        snapshot=perf_counter()-phase;phase=perf_counter();tokens=self.source_spans[0].token_ids
        for i in range(max(0,old-2),len(tokens)-2):self._postings.setdefault(tokens[i:i+3],[]).append(i)
        return {'source_snapshot_copy_seconds':snapshot,'source_index_update_seconds':perf_counter()-phase}
