"""Lossless column encoding for complete full-catalog per-layer tables.

Identical nested fields are written once. Varying native values remain exact
ordered arrays. This transport makes no new graph or completeness assertion.
"""
from copy import deepcopy
import hashlib

from .source_catalog_wire import SourceCatalogWire
from .source_foundation import canonical,require

RULES=('\n\nComplete per-layer tables may use column_groups. Each group gives layer_indices and a columns '
       'tree. A constant node repeats its exact value for every index in that group; a values node supplies '
       'one value per group index in order; fields reconstructs an object from named child columns; '
       'items reconstructs an array from child columns. Reconstruct each row and add its layer_id from '
       'the catalog position. Without row_layer_indices every registered index occurs exactly once. '
       'A partial table instead gives row_layer_indices in its exact original row order; every listed '
       'index occurs once, and unlisted layers have no row in that table. Coverage and collection '
       'fields still determine evidence sufficiency; a partial table does not establish omitted negatives. '
       'Family descriptors and column groups may replace layer_indices with layer_index_ranges: '
       'each [first,last] includes both endpoints in ascending order, with ranges concatenated in order. '
       'Layer ID list references, including tool selections, may use the same layer_index_ranges. '
       'A partial table may similarly use row_layer_ranges instead of row_layer_indices for its exact row order. Numeric values retain '
       'their native precision. Complete tables retain every negative row; partial tables retain only '
       'their stated rows, with native coverage unchanged.')


def _shape(value):
    if isinstance(value,dict):return {k:_shape(v) for k,v in value.items()}
    if isinstance(value,list):return [_shape(v) for v in value]
    return type(value).__name__


def _column(values):
    if all(canonical(v)==canonical(values[0]) for v in values):return {'constant':deepcopy(values[0])}
    first=values[0]
    if isinstance(first,dict) and all(isinstance(v,dict) and list(v)==list(first) for v in values):
        return {'fields':{k:_column([v[k] for v in values]) for k in first}}
    if isinstance(first,list) and all(isinstance(v,list) and len(v)==len(first) for v in values):
        return {'items':[_column([v[i] for v in values]) for i in range(len(first))]}
    return {'values':deepcopy(values)}


def _expand(column,size):
    require(isinstance(column,dict) and len(column)==1,'invalid table column')
    if 'constant' in column:return [deepcopy(column['constant']) for _ in range(size)]
    if 'values' in column:
        require(isinstance(column['values'],list) and len(column['values'])==size,'column length differs')
        return deepcopy(column['values'])
    if 'fields' in column:
        require(isinstance(column['fields'],dict),'invalid object columns')
        values={k:_expand(c,size) for k,c in column['fields'].items()}
        return [{k:v[i] for k,v in values.items()} for i in range(size)]
    require(set(column)=={'items'} and isinstance(column['items'],list),'invalid array columns')
    values=[_expand(c,size) for c in column['items']]
    return [[v[i] for v in values] for i in range(size)]


def _index_fields(indices):
    ranges=[]
    for i in indices:
        if ranges and i==ranges[-1][1]+1:ranges[-1][1]=i
        else:ranges.append([i,i])
    return min(({'layer_indices':indices},{'layer_index_ranges':ranges}),key=canonical_length)


def canonical_length(value):
    return len(canonical(value))


def _indices(group,total):
    if 'layer_indices' in group:return group['layer_indices']
    ranges=group['layer_index_ranges']
    require(isinstance(ranges,list) and ranges and all(isinstance(r,list) and len(r)==2
        and all(type(i) is int for i in r) and 0<=r[0]<=r[1]<total for r in ranges),'invalid column index ranges')
    return [i for first,last in ranges for i in range(first,last+1)]


class TableCatalogWire(SourceCatalogWire):
    def _list(self,values):
        standard=super()._list(values)
        if values and all(isinstance(n,str) and n in self.positions for n in values):
            encoded={**self.reference,**_index_fields([self.positions[n] for n in values])}
            return min((standard,encoded),key=canonical_length)
        return standard

    def descriptor(self,scope):
        result=super().descriptor(scope)
        for family in result['families']:
            indices=family.pop('layer_indices')
            family.update(_index_fields(indices))
        return result

    def pack(self,value,key=None):
        standard=super().pack(value,key)
        if (key=='layer_results' and isinstance(value,list) and value
                and all(isinstance(r,dict) and r.get('layer_id') in self.positions for r in value)
                and len({r['layer_id'] for r in value})==len(value)):
            groups={}
            order=[self.positions[r['layer_id']] for r in value]
            for i,row in zip(order,value):
                rest={k:v for k,v in row.items() if k!='layer_id'}
                cell=groups.setdefault(canonical(_shape(rest)),{'layer_indices':[],'values':[]})
                cell['layer_indices'].append(i);cell['values'].append(rest)
            result={**self.reference,'column_groups':[{**_index_fields(g['layer_indices']),'columns':_column(g['values'])}
                                                     for g in groups.values()]}
            if order!=list(range(len(self.names))):
                fields=_index_fields(order)
                name='row_layer_ranges' if 'layer_index_ranges' in fields else 'row_layer_indices'
                result[name]=next(iter(fields.values()))
            return min((standard,result),key=lambda item:len(canonical(item)))
        return standard

    def unpack(self,value,key=None):
        if isinstance(value,dict) and 'column_groups' in value and 'layer_catalog_ref' in value:
            require(key=='layer_results' and set(value) in (set(self.reference)|{'column_groups'},
                    set(self.reference)|{'column_groups','row_layer_indices'},
                    set(self.reference)|{'column_groups','row_layer_ranges'}),'invalid column table fields')
            require(all(value.get(k)==v for k,v in self.reference.items()),'column table names another catalog')
            require(isinstance(value['column_groups'],list),'invalid column groups')
            rows={}
            for group in value['column_groups']:
                require(isinstance(group,dict) and set(group) in ({'layer_indices','columns'},
                    {'layer_index_ranges','columns'}),'invalid column group')
                positions=_indices(group,len(self.names))
                require(isinstance(positions,list) and positions and all(type(i) is int and 0<=i<len(self.names)
                    for i in positions),'invalid column table indices')
                values=_expand(group['columns'],len(positions))
                for i,rest in zip(positions,values):
                    require(i not in rows and isinstance(rest,dict) and 'layer_id' not in rest,'duplicate or invalid column row')
                    rows[i]={'layer_id':self.names[i],**rest}
            order=(_indices({'layer_index_ranges':value['row_layer_ranges']},len(self.names))
                   if 'row_layer_ranges' in value else value.get('row_layer_indices',list(range(len(self.names)))))
            require(isinstance(order,list) and all(type(i) is int and 0<=i<len(self.names) for i in order)
                    and len(order)==len(set(order)) and set(rows)==set(order),'column table is incomplete')
            return [rows[i] for i in order]
        if isinstance(value,dict) and 'layer_index_ranges' in value and 'layer_catalog_ref' in value:
            require(key in self.LIST_KEYS and set(value)==set(self.reference)|{'layer_index_ranges'},
                    'invalid range layer list fields')
            require(all(value.get(k)==v for k,v in self.reference.items()),'range list names another catalog')
            return [self.names[i] for i in _indices(value,len(self.names))]
        return super().unpack(value,key)

    def _tools(self,tools):
        revised=super()._tools(tools)
        for tool in revised:
            scope=tool.get('function',{}).get('parameters',{}).get('properties',{}).get('layer_scope',{})
            layer_ids=scope.get('properties',{}).get('layer_ids',{})
            if 'oneOf' not in layer_ids:continue
            fields={'layer_catalog_ref':{'type':'string','const':self.reference['layer_catalog_ref']},
                    'layer_count':{'type':'integer','const':len(self.names)},
                    'layer_index_ranges':{'type':'array','minItems':1,'items':{'type':'array','minItems':2,'maxItems':2,
                        'items':{'type':'integer','minimum':0,'maximum':len(self.names)-1}}}}
            layer_ids['oneOf'].append({'type':'object','properties':fields,'required':list(fields),'additionalProperties':False})
        return revised

    def compact_row(self,row,contract_version):
        revised=super().compact_row(row,contract_version)
        if revised['metadata'].get('wire_format')=='source_catalog':
            revised['messages'][0]['content']+=RULES
            revised['metadata']['system_prompt_sha256']=hashlib.sha256(revised['messages'][0]['content'].encode()).hexdigest()
        return revised

    def expand_row(self,row,contract):
        revised=deepcopy(row)
        if row['metadata'].get('wire_format')=='source_catalog':
            require(revised['messages'][0]['content'].endswith(RULES),'column table rules changed')
            revised['messages'][0]['content']=revised['messages'][0]['content'][:-len(RULES)]
        return super().expand_row(revised,contract)
