"""Lossless catalog transport for full-population S2 task observations.

The complete native source is used for every execution. Compression changes
only its wire representation; native validation always checks expansion.
"""
from copy import deepcopy
import hashlib
import json

from .s2_full_source import CatalogWire
from .s2_multiplex import MultiplexRuntime
from .s2_trace_policy_v2 import PublicGraph
from .source_foundation import canonical, fingerprint, require


RULES = ('\n\nFull-source catalog transport: task metadata describes registered layers of the entire '
         'pinned multiplex, with complete native adjacency and global membership. A layer_catalog_ref '
         'and layer_count name the full registered inventory in its original order. Lists of layer IDs '
         'may be encoded by this reference, with except_layer_ids excluding exactly those named. '
         'A layer_indices list instead gives the zero-based positions in that pinned catalog, in '
         'the original result order. Preserve indices exactly; their list is the full stated result. '
         'These encodings also apply to layer ID lists in tool arguments; they denote exactly the '
         'same native layer selection. Per-layer tables may group catalog indices with identical '
         'value objects; every registered index occurs once in a complete grouped table. '
         'Per-layer result tables may use default plus exceptions: apply default to every catalog '
         'layer, replacing the listed exceptions. These references are complete native results. '
         'The active layers descriptor gives default_direction and direction_exceptions for the full '
         'inventory; selected_layers gives task-relevant explicit metadata, and families gives exact '
         'canonical family population counts, including zero counts. selected_layers contains every '
         'registered layer explicitly named by the request; unregistered_layer_ids lists exactly '
         'the explicitly requested names absent from the complete pinned inventory. '
         'An all-layer request covers the entire referenced inventory. '
         'Retain references and exceptions in answers. Do not interpret a compressed complete result '
         'as a preview or infer that omitted default rows are unchecked. Stored symmetric float32 '
         'networks do not establish original directed arcs or exact original decimal weights.')


class SourceCatalogWire(CatalogWire):
    LIST_KEYS = CatalogWire.LIST_KEYS | {
        'layer_ids', 'resolved_layer_ids', 'layers_with_gene', 'present_layer_ids', 'absent_layer_ids',
        'positive_layer_ids', 'negative_layer_ids', 'checked_layers', 'unchecked_layers',
    }

    def __init__(self, view, representation, active_layers=None):
        super().__init__(view, representation)
        self.active_layers = active_layers
        self.positions = {name:i for i,name in enumerate(self.names)}
        self.reference = {'layer_catalog_ref': fingerprint(PublicGraph.from_view(view).to_dict()),
                          'layer_count': len(self.names)}

    def _list(self, values):
        if not all(isinstance(name,str) for name in values): return values
        standard=super()._list(values)
        if len(values)>8 and all(name in self.positions for name in values):
            indexed={**self.reference,'layer_indices':[self.positions[name] for name in values]}
            return min((standard,indexed),key=lambda value:len(canonical(value)))
        return standard

    def unpack(self,value,key=None):
        if isinstance(value,dict) and 'groups' in value and 'layer_catalog_ref' in value:
            require(key=='layer_results' and set(value)==set(self.reference)|{'groups'},
                    'grouped layer table has unsupported fields')
            require(all(value.get(k)==v for k,v in self.reference.items()),'grouped table names another catalog')
            require(isinstance(value['groups'],list),'invalid grouped layer table')
            rows={}
            for group in value['groups']:
                require(isinstance(group,dict) and set(group)=={'layer_indices','value'},'invalid layer table group')
                indices=group['layer_indices']
                require(isinstance(indices,list) and indices and all(type(i) is int and 0<=i<len(self.names)
                    for i in indices),'invalid grouped layer index')
                require(isinstance(group['value'],dict) and 'layer_id' not in group['value'],
                        'group value must not override layer identity')
                result=self.unpack(group['value'])
                for i in indices:
                    require(i not in rows,'duplicate grouped layer index')
                    rows[i]={'layer_id':self.names[i],**deepcopy(result)}
            require(set(rows)==set(range(len(self.names))),'grouped layer table is incomplete')
            return [rows[i] for i in range(len(self.names))]
        if isinstance(value,dict) and 'layer_indices' in value and 'layer_catalog_ref' in value:
            require(key in self.LIST_KEYS and set(value)==set(self.reference)|{'layer_indices'},
                    'indexed layer list has unsupported fields')
            require(all(value.get(k)==v for k,v in self.reference.items()),'indexed list names another catalog')
            require(isinstance(value['layer_indices'],list) and all(type(i) is int and 0<=i<len(self.names)
                for i in value['layer_indices']),'invalid layer catalog index')
            return [self.names[i] for i in value['layer_indices']]
        return super().unpack(value,key)

    def descriptor(self, scope):
        selected = set(scope.get('layer_ids', [])) if isinstance(scope, dict) else set()
        metadata_rows={row['layer_id']:row for row in self.active_layers} if self.active_layers is not None else {}
        runtime=MultiplexRuntime(self.view)
        families = {family:{'layer_family':family,'layer_count':0,'directed_layer_count':0,'layer_indices':[]}
                    for family in runtime.families}
        for name in self.names:
            family = runtime.family_of(name)
            cell = families.setdefault(family, {'layer_family': family, 'layer_count': 0,
                                                'directed_layer_count': 0,'layer_indices':[]})
            cell['layer_count'] += 1
            cell['directed_layer_count'] += int(self.view.layers[name].directed)
            cell['layer_indices'].append(self.positions[name])
        default = max((False, True), key=lambda d: sum(self.view.layers[n].directed == d for n in self.names))
        return {**self.reference, 'representation': self.representation, 'default_direction': default,
            'direction_exceptions': [{'layer_id': n, 'directed': self.view.layers[n].directed}
                for n in self.names if self.view.layers[n].directed != default],
            'selected_layers': [deepcopy(metadata_rows.get(n,{'layer_id': n, 'directed': self.view.layers[n].directed}))
                for n in self.names if n in selected], 'unregistered_layer_ids':sorted(selected-set(self.names)),
            'families': list(families.values())}

    def pack(self,value,key=None):
        if key=='layer_results' and isinstance(value,list) and value and [r['layer_id'] for r in value]==self.names:
            grouped={}
            for i,row in enumerate(value):
                rest={k:v for k,v in row.items() if k!='layer_id'}
                group=grouped.setdefault(canonical(rest),{'layer_indices':[],'value':self.pack(rest)})
                group['layer_indices'].append(i)
            encoded={**self.reference,'groups':list(grouped.values())}
            standard=super().pack(value,key)
            return min((standard,encoded),key=lambda item:len(canonical(item)))
        return super().pack(value,key)

    def _tools(self,tools):
        revised=deepcopy(tools)
        reference={'layer_catalog_ref':{'type':'string','const':self.reference['layer_catalog_ref']},
                   'layer_count':{'type':'integer','const':len(self.names)}}
        for tool in revised:
            scope=tool.get('function',{}).get('parameters',{}).get('properties',{}).get('layer_scope',{})
            properties=scope.get('properties',{})
            original=properties.get('layer_ids')
            if original is None:continue
            choices=[]
            for field,schema in [(None,None),('except_layer_ids',deepcopy(original)),
                                 ('layer_indices',{'type':'array','items':{'type':'integer','minimum':0,'maximum':len(self.names)-1}})]:
                fields=deepcopy(reference)
                if field:fields[field]=schema
                choices.append({'type':'object','properties':fields,'required':list(fields),'additionalProperties':False})
            properties['layer_ids']={'oneOf':[original,*choices]}
        return revised

    def compact_row(self, row, contract_version):
        revised = deepcopy(row)
        harness = json.loads(revised['messages'][1]['content'])
        if 'layers' not in harness['active_graph']:
            return revised
        harness['active_graph']['layers'] = self.descriptor(row['metadata'].get('layer_scope'))
        harness['observations'] = self.pack(harness['observations'])
        revised['messages'][1]['content'] = canonical(harness)
        for message in revised['messages'][3:]:
            if 'content' in message: message['content'] = self.pack(message['content'])
            if 'tool_call' in message:message['tool_call']['arguments']=self.pack(message['tool_call']['arguments'])
        revised['tools']=self._tools(revised['tools'])
        revised['messages'][0]['content'] += RULES
        revised['metadata'].update(wire_format='source_catalog', tool_contract_version=contract_version,
            system_prompt_sha256=hashlib.sha256(revised['messages'][0]['content'].encode()).hexdigest())
        return revised

    def expand_row(self, row, contract):
        if row['metadata'].get('wire_format') != 'source_catalog': return deepcopy(row)
        expanded = deepcopy(row)
        require(expanded['messages'][0]['content'] == contract['system_prompt'] + RULES, 'catalog system prompt changed')
        harness = json.loads(expanded['messages'][1]['content'])
        require(harness['active_graph']['layers'] == self.descriptor(row['metadata'].get('layer_scope')),
                'catalog direction or population metadata changed')
        harness['active_graph']['layers'] = PublicGraph.from_view(self.view).to_dict()['layers']
        harness['observations'] = self.unpack(harness['observations'])
        if self.active_layers is not None:
            harness['active_graph']['layers'] = deepcopy(self.active_layers)
        expanded['messages'][1]['content'] = canonical(harness)
        for message in expanded['messages'][3:]:
            if 'content' in message: message['content'] = self.unpack(message['content'])
            if 'tool_call' in message:message['tool_call']['arguments']=self.unpack(message['tool_call']['arguments'])
        expanded['tools']=deepcopy(contract.get('tools',row['tools']))
        expanded['messages'][0]['content'] = contract['system_prompt']
        expanded['metadata'].pop('wire_format')
        expanded['metadata'].update(tool_contract_version=contract['contract_version'],
            system_prompt_sha256=hashlib.sha256(contract['system_prompt'].encode()).hexdigest())
        return expanded

    def compact_reasoning(self, text, known_lists=()):
        """Refer to visible catalog defaults instead of listing the full inventory."""
        for names in (self.names, sorted(self.names)):
            for sequence in (str(names), '[' + ', '.join(names) + ']', ', '.join(names)):
                if len(names) > 8 and sequence in text:
                    text = text.replace(sequence, f'the {len(names)} layers of the pinned catalog')
        for names in known_lists:
            if len(names)<=8 or not all(isinstance(n,str) and n in self.positions for n in names):continue
            indices=[self.positions[n] for n in names]
            runs=[];start=last=indices[0]
            for index in indices[1:]:
                if index==last+1:last=index
                else:
                    runs.append(str(start) if start==last else f'{start} through {last}')
                    start=last=index
            runs.append(str(start) if start==last else f'{start} through {last}')
            descriptions=['catalog indices '+str(indices),'catalog indices '+', '.join(runs)]
            if indices==sorted(set(indices)):
                omitted=sorted(set(range(len(self.names)))-set(indices))
                if not omitted:descriptions.append(f'all {len(self.names)} catalog indices')
                elif len(omitted)<=8:
                    descriptions.append(f'all {len(self.names)} catalog indices except {omitted}')
            description=min(descriptions,key=len)
            for sequence in (str(names),'['+', '.join(names)+']'):
                text=text.replace(sequence,description)
        for name in sorted(self.names,key=len,reverse=True):
            text=text.replace(name,f'catalog layer index {self.positions[name]}')
        return text
