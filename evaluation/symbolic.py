"""Opt-in reward for bounded, exact, unit-free numeric expressions.

Only a small grammar is accepted; no Python expression evaluation is used.
Unsupported answers deliberately remain ungraded.
"""
from __future__ import annotations

import re
from fractions import Fraction

from .rational import exact_rational, final_surface

_TOKEN = re.compile(r'\s*(\\(?:dfrac|tfrac|frac|sqrt|pi|cdot|times)|\d+(?:\.\d+)?|[a-z]|[+*/^(){}-])')


def parse_exact(text):
    import sympy as s
    if not isinstance(text, str) or len(text) > 100:
        return None
    value = exact_rational(text)
    if value is not None:
        return s.Rational(value.numerator, value.denominator)
    text = text.strip().replace('−', '-').replace('π', r'\pi').replace('²','^{2}').replace('³','^{3}').replace('\\left', '').replace('\\right', '')
    text = text.replace('\\,', '').replace('\\!', '').replace('\\ ', '')
    text = re.sub(r'(?<=\d),(?=\d{3}(?:\D|$))', '', text)
    # TeX permits a single digit without braces as either fraction argument.
    text = re.sub(r'\\([dt]?frac)\s*(\{[^{}]*\}|\d)\s*(\{[^{}]*\}|\d)',
                  lambda m: '\\'+m[1]+(m[2] if m[2].startswith('{') else '{'+m[2]+'}')
                  +(m[3] if m[3].startswith('{') else '{'+m[3]+'}'), text)
    text = re.sub(r'\\sqrt\s*(\d)(?!\d)',r'\\sqrt{\1}',text)
    # Juxtaposed integer and fraction is ambiguous (mixed number vs product).
    if re.search(r'\d\s*\\[dt]?frac', text): return None
    for left, right in ((r'\(',r'\)'), ('$', '$')):
        if text.startswith(left) and text.endswith(right):
            text = text[len(left):-len(right)].strip()
            break
    if re.search(r'[a-z]{2}', re.sub(r'\\[A-Za-z]+', '', text)):return None
    tokens=[]; pos=0
    while pos < len(text):
        match=_TOKEN.match(text,pos)
        if not match: return None
        token=match.group(1); pos=match.end()
        if token[0].isdigit() and len(token)>12: return None
        tokens.append(token)
    if not tokens or len(tokens)>40: return None
    if any(tokens[j] == '^' and j >= 2 and tokens[j-2] in ('+', '-')
           and (j == 2 or tokens[j-3] in ('(', '{', '*', '/')) for j in range(len(tokens))):
        return None
    i=0
    def expression():
        nonlocal i
        x=term()
        while i<len(tokens) and tokens[i] in ('+','-'):
            op=tokens[i];i+=1;y=term();x=x+y if op=='+' else x-y
        return x
    def term():
        nonlocal i
        x=power()
        while i<len(tokens):
            op=tokens[i]
            if op in ('*','/','\\cdot','\\times'):
                i+=1;y=power()
                if op=='/' and y.free_symbols:raise ValueError('symbolic denominator')
                x=x/y if op=='/' else x*y
            elif op in ('(', '{', '\\pi','\\sqrt','\\frac','\\dfrac','\\tfrac') or op[0].isdigit() or re.fullmatch(r'[a-z]',op):
                x=x*power()
            else: break
        return x
    def power():
        nonlocal i
        x=atom()
        if i<len(tokens) and tokens[i]=='^':
            i+=1;y=atom()
            if not y.is_Integer or abs(int(y))>32: raise ValueError('power')
            x=x**y
        return x
    def group():
        nonlocal i
        if i>=len(tokens) or tokens[i] not in ('{','('): raise ValueError('group')
        end='}' if tokens[i]=='{' else ')';i+=1;x=expression()
        if i>=len(tokens) or tokens[i]!=end: raise ValueError('unbalanced')
        i+=1;return x
    def atom():
        nonlocal i
        if i>=len(tokens): raise ValueError('missing')
        t=tokens[i];i+=1
        if t in ('+','-'): return atom() if t=='+' else -atom()
        if t in ('{','('): i-=1;return group()
        if t=='\\pi': return s.pi
        if t=='i': return s.I
        if re.fullmatch(r'[a-z]',t): return s.Symbol(t, real=True)
        if t=='\\sqrt': return s.sqrt(group())
        if t in ('\\frac','\\dfrac','\\tfrac'):
            numerator=group();denominator=group()
            if denominator.free_symbols:raise ValueError('symbolic denominator')
            return numerator/denominator
        if t[0].isdigit(): return s.Rational(t)
        raise ValueError('token')
    try:
        result=expression()
        if i!=len(tokens) or result.has(s.zoo,s.oo,-s.oo,s.nan) or result.is_finite is False: return None
        if s.count_ops(result)>40: return None
        return result
    except (ValueError,TypeError,ZeroDivisionError,OverflowError,RecursionError):
        return None


def parse_answer(text):
    """Return a typed value; tuples and assignments never equal plain scalars."""
    if not isinstance(text, str) or len(text)>100: return None
    raw=text.strip().replace('\\left','').replace('\\right','')
    # Some source records contain double-escaped TeX commands, not line breaks.
    raw=re.sub(r'\\\\(?=(?:dfrac|tfrac|frac|sqrt|pi|geqslant|leqslant|geq|leq|neq)\b)',lambda _: '\\',raw)
    raw=raw.replace('\\geqslant',r'\geq').replace('\\leqslant',r'\leq')
    matrix=re.fullmatch(r'\\begin\{(p|b|v|)matrix\}(.*?)\\end\{\1matrix\}',raw,flags=re.S)
    if matrix:
        # Determinant bars carry different semantics from a matrix.
        if matrix[1]=='v':return None
        matrix_rows=re.split(r'\\\\',matrix[2]); parsed=[]
        if not 1<=len(matrix_rows)<=6:return None
        for line in matrix_rows:
            cells=line.split('&')
            if not 1<=len(cells)<=6:return None
            values=[parse_exact(cell.strip()) for cell in cells]
            if any(v is None for v in values):return None
            parsed.append(tuple(values))
        if len({len(row) for row in parsed})!=1:return None
        return ('matrix',tuple(parsed))
    if m:=re.fullmatch(r'\\text\s*\{\s*([A-E])\s*\}',raw):
        return ('choice',m[1])
    if raw.startswith(r'\pm'):
        value=parse_exact(raw[3:].strip())
        if value is None or value.free_symbols:return None
        return ('finite_set',frozenset((value,-value)))
    # Explicit finite sets are unordered; arbitrary comma lists remain ambiguous.
    if raw.startswith(r'\{') and raw.endswith(r'\}'):
        body=raw[2:-2];parts=body.split(',')
        if not 1<=len(parts)<=8:return None
        values=[parse_exact(x) for x in parts]
        return ('finite_set',frozenset(values)) if all(v is not None for v in values) else None
    alternatives=re.sub(r'\\text\s*\{\s*or\s*\}', ' or ',raw,flags=re.I)
    if re.search(r'\bor\b',alternatives,flags=re.I):
        pieces=re.split(r'\s*,\s*|\s+or\s+',alternatives,flags=re.I)
        pieces=[x.strip() for x in pieces if x.strip()]
        if not 2<=len(pieces)<=8:return None
        values=[parse_exact(x) for x in pieces]
        if all(v is not None and not v.free_symbols for v in values):return ('finite_set',frozenset(values))
        return None
    if m:=re.fullmatch(r'(.+?)\s*\\(?:text|mathrm)\s*\{\s*([A-Za-z][A-Za-z /.-]{0,39})\s*\}(?:\^\{?([23])\}?)?',raw):
        value=parse_exact(m[1].rstrip(' \\,'))
        unit=' '.join(m[2].lower().split())
        return ('quantity',unit+('^'+m[3] if m[3] else ''),value) if value is not None and not value.free_symbols else None
    if m:=re.fullmatch(r'(.+?)\s*(km/h|km|cm|kg|ml|mph)',raw):
        value=parse_exact(m[1].rstrip(' \\,'))
        return ('quantity',m[2],value) if value is not None and not value.free_symbols else None
    if re.fullmatch(r'\$\s*[+-]?[0-9][0-9,.]*',raw):
        value=parse_exact(raw[1:].strip())
        return ('currency_usd',value) if value is not None else None
    if m:=re.fullmatch(r'([+-]?\d+)\s*:\s*([+-]?\d+)',raw):
        if int(m[2])==0:return None
        return ('ratio',Fraction(int(m[1]),int(m[2])))
    if m:=re.fullmatch(r'([+-]?)(\d+)\s*\\[dt]?frac\s*\{(\d+)\}\s*\{(\d+)\}',raw):
        try:
            whole, numerator, denominator=map(int,m.group(2,3,4))
            if denominator==0 or numerator>=denominator:return None
            value=Fraction(whole)+Fraction(numerator,denominator)
            if m[1]=='-':value=-value
            return ('scalar',parse_exact(str(value)))
        except (ValueError,ZeroDivisionError):return None
    if raw.endswith((r'^\circ',r'^{\circ}','°')):
        suffix=next(x for x in (r'^\circ',r'^{\circ}','°') if raw.endswith(x))
        value=parse_exact(raw[:-len(suffix)])
        return ('degrees',value) if value is not None and value.is_real is True else None
    if raw.startswith(r'\$'):
        value=parse_exact(raw[2:].strip())
        return ('currency_usd',value) if value is not None and value.is_real is True else None
    relation=re.fullmatch(r'(.+?)\s*(\\geq|\\leq|\\neq|>=|<=|!=|>|<|=)\s*(.+)',raw)
    if relation and not re.fullmatch(r'[a-zA-Z]\s*=.*',raw):
        left,right=parse_exact(relation[1]),parse_exact(relation[3])
        if left is None or right is None:return None
        op={'\\geq':'>=','\\leq':'<=','\\neq':'!='}.get(relation[2],relation[2])
        return ('relation',op,left,right)
    # Distinguish interval notation from ordered tuples; preserve boundaries and union order.
    if r'\cup' in raw or r'\infty' in raw or raw.startswith('[') or raw.endswith(']'):
        pieces=raw.split(r'\cup'); intervals=[]
        if len(pieces)>8:return None
        for piece in pieces:
            piece=piece.strip()
            if len(piece)<5 or piece[0] not in '[(' or piece[-1] not in '])':return None
            body=piece[1:-1]; depth=0; cuts=[]
            for i,ch in enumerate(body):
                if ch in '({':depth+=1
                elif ch in ')}':depth-=1
                elif ch==',' and depth==0:cuts.append(i)
                if depth<0:return None
            if depth or len(cuts)!=1:return None
            ends=[]
            for token in (body[:cuts[0]].strip(),body[cuts[0]+1:].strip()):
                v=token.replace(' ','')
                if v in (r'-\infty',r'\infty',r'+\infty'):ends.append(v)
                else:
                    z=parse_exact(token)
                    if z is None or z.is_real is not True:return None
                    ends.append(z)
            if ends[0] in (r'\infty',r'+\infty') or ends[1]==r'-\infty':return None
            if (isinstance(ends[0],str) and piece[0]=='[') or (isinstance(ends[1],str) and piece[-1]==']'):return None
            intervals.append((piece[0],ends[0],ends[1],piece[-1]))
        return ('interval',tuple(intervals))
    if m:=re.fullmatch(r'([a-zA-Z])\s*=\s*(.+)',raw):
        value=parse_exact(m[2])
        return ('assignment',m[1],value) if value is not None else None
    if raw.endswith((r'\%', '%')):
        value=parse_exact(raw[:-2] if raw.endswith(r'\%') else raw[:-1])
        return ('scalar',value/100) if value is not None else None
    # Parenthesized comma-separated values are compared positionally only.
    if raw.startswith('(') and raw.endswith(')'):
        parts=[];depth=0;start=1
        for i,ch in enumerate(raw[1:-1],1):
            if ch in '({': depth+=1
            elif ch in ')}': depth-=1
            elif ch==',' and depth==0: parts.append(raw[start:i]);start=i+1
            if depth<0:return None
        if parts and depth==0:
            parts.append(raw[start:-1]); values=[parse_exact(p) for p in parts]
            if 2<=len(values)<=5 and all(v is not None for v in values): return ('ordered',tuple(values))
            return None
    value=parse_exact(raw)
    return (('symbolic' if value.free_symbols else 'scalar'),value) if value is not None else None


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    if data_source != 'qwen3_mopd/math': raise ValueError('unsupported reward data source')
    surface=final_surface(solution_str)
    expected, predicted=parse_answer(ground_truth),parse_answer(surface)
    correct=float(expected is not None and predicted is not None and expected == predicted)
    return {'score':correct,'correct':correct,'answer_extracted':float(surface is not None)}
