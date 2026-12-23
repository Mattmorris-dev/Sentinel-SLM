#!/usr/bin/env python3
"""bench_hard.py — 40 harder coding tasks in bench.py's format (the 200-question bench is nearly maxed out).

  python3 finetune/bench_hard.py OUT.json      check every test against a reference answer, then write the bench
  python3 finetune/bench.py run OUT.json MODEL.gguf RESULT.json SENTINEL_BIN

Never train on these: build_sft12.py drops anything that resembles them.
"""
import json, os, subprocess, sys, tempfile

PY = [  # (question after "Write a Python function ", tests, reference answer)
("merge_intervals(intervals) that merges overlapping [start, end] intervals and returns them sorted.",
 "assert [list(x) for x in merge_intervals([[8,10],[1,3],[2,6]])]==[[1,6],[8,10]]\nassert merge_intervals([])==[]\nassert [list(x) for x in merge_intervals([[1,9],[2,3]])]==[[1,9]]",
 "def merge_intervals(v):\n    o=[]\n    for a,b in sorted(v):\n        if o and a<=o[-1][1]: o[-1][1]=max(o[-1][1],b)\n        else: o.append([a,b])\n    return o"),
("balanced(s) that returns True if the brackets (), [] and {} in s are correctly nested, ignoring other characters.",
 "assert balanced('a(b[c]{d})')\nassert not balanced('(]')\nassert not balanced('((')\nassert not balanced(')(')\nassert balanced('')",
 "def balanced(s):\n    k=[];m={')':'(',']':'[','}':'{'}\n    for c in s:\n        if c in '([{': k.append(c)\n        elif c in m:\n            if not k or k.pop()!=m[c]: return False\n    return not k"),
("roman(n) that converts an integer from 1 to 3999 to a Roman numeral string.",
 "assert roman(1994)=='MCMXCIV'\nassert roman(4)=='IV'\nassert roman(3999)=='MMMCMXCIX'",
 "def roman(n):\n    o=''\n    for v,s in zip((1000,900,500,400,100,90,50,40,10,9,5,4,1),'M CM D CD C XC L XL X IX V IV I'.split()):\n        while n>=v: o+=s;n-=v\n    return o"),
("rle(s) that run-length encodes a string, so 'aaabcc' becomes 'a3b1c2'.",
 "assert rle('aaabcc')=='a3b1c2'\nassert rle('')==''\nassert rle('z')=='z1'",
 "import itertools\ndef rle(s): return ''.join(k+str(len(list(g))) for k,g in itertools.groupby(s))"),
("transpose(m) that returns the transpose of a matrix given as a list of lists.",
 "assert [list(r) for r in transpose([[1,2,3],[4,5,6]])]==[[1,4],[2,5],[3,6]]",
 "def transpose(m): return [list(r) for r in zip(*m)]"),
("top_k(words, k) that returns the k most common words, most common first, breaking ties alphabetically.",
 "assert list(top_k(['b','a','b','c','a','d'],3))==['a','b','c']\nassert list(top_k(['x','y','y'],1))==['y']",
 "def top_k(w,k): return sorted(set(w),key=lambda x:(-w.count(x),x))[:k]"),
("edit_distance(a, b) that returns the Levenshtein distance between two strings.",
 "assert edit_distance('kitten','sitting')==3\nassert edit_distance('','abc')==3\nassert edit_distance('same','same')==0",
 "def edit_distance(a,b):\n    p=list(range(len(b)+1))\n    for i,x in enumerate(a,1):\n        q=[i]\n        for j,y in enumerate(b,1): q.append(min(q[-1]+1,p[j]+1,p[j-1]+(x!=y)))\n        p=q\n    return p[-1]"),
("human_size(n) that formats a byte count using units B, KB, MB, GB with 1024 per step and one decimal place, for example human_size(1536) returns '1.5 KB' and human_size(10) returns '10.0 B'.",
 "assert human_size(1536)=='1.5 KB'\nassert human_size(10)=='10.0 B'\nassert human_size(1048576)=='1.0 MB'\nassert human_size(5*1024**4)=='5120.0 GB'",
 "def human_size(n):\n    for u in ('B','KB','MB'):\n        if n<1024: return f'{n:.1f} {u}'\n        n/=1024\n    return f'{n:.1f} GB'"),
("shortest_path(graph, start, goal) that returns the shortest path as a list of nodes in an unweighted graph given as a dict of neighbour lists, or None if there is no path.",
 "g={'a':['b','c'],'b':['d'],'c':['d'],'d':['e'],'e':[],'z':[]}\nr=shortest_path(g,'a','e')\nassert len(r)==4 and r[0]=='a' and r[-1]=='e'\nassert shortest_path(g,'a','z') is None\nassert shortest_path(g,'a','a')==['a']",
 "def shortest_path(g,s,t):\n    q=[[s]];seen={s}\n    while q:\n        p=q.pop(0)\n        if p[-1]==t: return p\n        for n in g.get(p[-1],[]):\n            if n not in seen: seen.add(n);q.append(p+[n])\n    return None"),
("topo_sort(deps) that takes a dict mapping each task to the list of tasks it depends on and returns an order in which every task comes after its dependencies. Raise ValueError if there is a cycle.",
 "o=list(topo_sort({'a':['b','c'],'b':['c'],'c':[]}))\nassert o==['c','b','a']\ntry:\n    topo_sort({'a':['b'],'b':['a']})\n    assert False,'no error'\nexcept ValueError: pass",
 "def topo_sort(d):\n    o=[];st={}\n    def v(n):\n        if st.get(n)==1: raise ValueError('cycle')\n        if n in st: return\n        st[n]=1\n        for m in d.get(n,[]): v(m)\n        st[n]=2;o.append(n)\n    for n in d: v(n)\n    return o"),
("rotate(lst, k) that returns a new list rotated to the right by k positions. k can be larger than the list, and the list can be empty.",
 "assert rotate([1,2,3,4,5],2)==[4,5,1,2,3]\nassert rotate([1,2,3],4)==[3,1,2]\nassert rotate([],3)==[]\nassert rotate([1,2],0)==[1,2]",
 "def rotate(l,k):\n    if not l: return []\n    k%=len(l)\n    return l[-k:]+l[:-k] if k else l[:]"),
("deep_get(d, path, default=None) that reads a value from nested dicts using a dotted path such as 'a.b.c', returning default if any part is missing.",
 "d={'a':{'b':{'c':5}},'x':0}\nassert deep_get(d,'a.b.c')==5\nassert deep_get(d,'a.q.c','no')=='no'\nassert deep_get(d,'x')==0\nassert deep_get(d,'x.y') is None",
 "def deep_get(d,p,default=None):\n    for k in p.split('.'):\n        if not isinstance(d,dict) or k not in d: return default\n        d=d[k]\n    return d"),
("snake_case(s) that converts a camelCase or PascalCase name to snake_case.",
 "assert snake_case('camelCase')=='camel_case'\nassert snake_case('PascalCaseName')=='pascal_case_name'\nassert snake_case('already')=='already'",
 "import re\ndef snake_case(s): return re.sub(r'(?<!^)(?=[A-Z])','_',s).lower()"),
("two_sum(nums, target) that returns the indices (i, j) with i < j of two numbers that add up to target, or None.",
 "assert tuple(two_sum([2,7,11,15],9))==(0,1)\nassert tuple(two_sum([3,3],6))==(0,1)\nassert two_sum([1,2],10) is None",
 "def two_sum(n,t):\n    s={}\n    for j,x in enumerate(n):\n        if t-x in s: return s[t-x],j\n        s[x]=j\n    return None"),
("parse_duration(s) that converts a string like '1h30m' or '45s' or '2d' to seconds, supporting d, h, m and s.",
 "assert parse_duration('1h30m')==5400\nassert parse_duration('45s')==45\nassert parse_duration('2d')==172800\nassert parse_duration('1d2h3m4s')==93784",
 "import re\ndef parse_duration(s): return sum(int(n)*{'d':86400,'h':3600,'m':60,'s':1}[u] for n,u in re.findall(r'(\\d+)([dhms])',s))"),
("in_subnet(ip, cidr) that returns True if an IPv4 address is inside a CIDR range such as '10.0.0.0/8'.",
 "assert in_subnet('10.1.2.3','10.0.0.0/8')\nassert not in_subnet('11.0.0.1','10.0.0.0/8')\nassert in_subnet('192.168.1.255','192.168.1.0/24')\nassert in_subnet('8.8.8.8','0.0.0.0/0')",
 "import ipaddress\ndef in_subnet(i,c): return ipaddress.ip_address(i) in ipaddress.ip_network(c)"),
("safe_join(base, name) that joins a file name to a base directory and raises ValueError if the result would be outside the base directory.",
 "import os\nassert os.path.normpath(safe_join('/srv/data','a/b.txt'))=='/srv/data/a/b.txt'\nfor bad in ('../etc/passwd','/etc/passwd','a/../../x','../data2/x'):\n    try:\n        safe_join('/srv/data',bad)\n    except ValueError: continue\n    assert False,bad",
 "import os\ndef safe_join(b,n):\n    b=os.path.realpath(b);p=os.path.realpath(os.path.join(b,n))\n    if os.path.commonpath([b,p])!=b: raise ValueError(n)\n    return p"),
("redact(text) that replaces every 16-digit card number (digits only, no spaces) with '****' followed by its last 4 digits.",
 "assert redact('pay 4111111111111111 now')=='pay ****1111 now'\nassert redact('id 12345')=='id 12345'\nassert redact('5500005555555559')=='****5559'",
 "import re\ndef redact(t): return re.sub(r'\\b\\d{12}(\\d{4})\\b',r'****\\1',t)"),
("luhn(number) that returns True if a string of digits passes the Luhn check.",
 "assert luhn('4111111111111111')\nassert not luhn('4111111111111112')\nassert luhn('79927398713')",
 "def luhn(n): return sum(sum(divmod(int(c)*(1+i%2),10)) for i,c in enumerate(reversed(n)))%10==0"),
("failed_ips(lines, limit) that takes SSH log lines like 'Failed password for root from 1.2.3.4 port 22 ssh2' and returns a sorted list of the IP addresses with at least limit failures.",
 "l=['Failed password for root from 1.2.3.4 port 22 ssh2']*3+['Failed password for invalid user bob from 5.6.7.8 port 9 ssh2','Accepted password for al from 9.9.9.9 port 1 ssh2']\nassert failed_ips(l,3)==['1.2.3.4']\nassert failed_ips(l,1)==['1.2.3.4','5.6.7.8']",
 "import re,collections\ndef failed_ips(l,k):\n    c=collections.Counter(m.group(1) for x in l for m in [re.search(r'Failed password .* from (\\S+)',x)] if m)\n    return sorted(i for i in c if c[i]>=k)"),
("group_by(items, key) that takes a list of dicts and returns a dict mapping each value of item[key] to the list of items with it.",
 "r=group_by([{'t':1,'v':'a'},{'t':2,'v':'b'},{'t':1,'v':'c'}],'t')\nassert r[1]==[{'t':1,'v':'a'},{'t':1,'v':'c'}] and len(r)==2",
 "def group_by(l,k):\n    o={}\n    for x in l: o.setdefault(x[k],[]).append(x)\n    return o"),
("spiral(m) that returns the elements of a matrix in clockwise spiral order starting at the top left.",
 "assert list(spiral([[1,2,3],[4,5,6],[7,8,9]]))==[1,2,3,6,9,8,7,4,5]\nassert list(spiral([[1,2,3,4]]))==[1,2,3,4]\nassert list(spiral([[1],[2]]))==[1,2]",
 "def spiral(m):\n    m=[list(r) for r in m];o=[]\n    while m:\n        o+=m.pop(0);m=[list(r) for r in zip(*m)][::-1]\n    return o"),
("coin_change(coins, amount) that returns the fewest coins that make up amount, or -1 if it can't be done.",
 "assert coin_change([1,3,4],6)==2\nassert coin_change([2],3)==-1\nassert coin_change([5],0)==0",
 "def coin_change(c,a):\n    d=[0]+[9e9]*a\n    for i in range(1,a+1):\n        for x in c:\n            if x<=i: d[i]=min(d[i],d[i-x]+1)\n    return d[a] if d[a]<9e9 else -1"),
("lcs(a, b) that returns the length of the longest common subsequence of two strings.",
 "assert lcs('abcde','ace')==3\nassert lcs('abc','xyz')==0\nassert lcs('AGGTAB','GXTXAYB')==4",
 "def lcs(a,b):\n    p=[0]*(len(b)+1)\n    for x in a:\n        q=[0]\n        for j,y in enumerate(b): q.append(p[j]+1 if x==y else max(p[j+1],q[-1]))\n        p=q\n    return p[-1]"),
("moving_average(nums, k) that returns the list of averages of each window of k consecutive numbers.",
 "assert [round(x,6) for x in moving_average([1,2,3,4],2)]==[1.5,2.5,3.5]\nassert list(moving_average([1,2],3))==[]",
 "def moving_average(n,k): return [sum(n[i:i+k])/k for i in range(len(n)-k+1)]"),
("compare_versions(a, b) that compares version strings like '1.2.10' and '1.2.9' numerically and returns -1, 0 or 1. Missing parts count as 0.",
 "assert compare_versions('1.2.10','1.2.9')==1\nassert compare_versions('1.0','1.0.0')==0\nassert compare_versions('1.9','1.10')==-1",
 "def compare_versions(a,b):\n    x,y=[list(map(int,v.split('.'))) for v in (a,b)]\n    n=max(len(x),len(y));x+=[0]*(n-len(x));y+=[0]*(n-len(y))\n    return (x>y)-(x<y)"),
("xor_bytes(data, key) that XORs a bytes object with a repeating bytes key and returns bytes.",
 "assert xor_bytes(xor_bytes(b'hello',b'ab'),b'ab')==b'hello'\nassert xor_bytes(b'\\x01\\x02\\x03',b'\\x01')==b'\\x00\\x03\\x02'",
 "def xor_bytes(d,k): return bytes(c^k[i%len(k)] for i,c in enumerate(d))"),
("permutations(s) that returns a sorted list of all distinct permutations of a string, without using itertools.",
 "assert list(permutations('aab'))==['aab','aba','baa']\nassert len(permutations('abcd'))==24",
 "def permutations(s):\n    if len(s)<2: return [s]\n    return sorted({c+p for i,c in enumerate(s) for p in permutations(s[:i]+s[i+1:])})"),
("diff_dicts(a, b) that returns a dict with the keys 'added', 'removed' and 'changed', each a sorted list of key names, describing how b differs from a.",
 "r=diff_dicts({'x':1,'y':2,'w':0},{'y':3,'z':4,'w':0})\nassert r=={'added':['z'],'removed':['x'],'changed':['y']}",
 "def diff_dicts(a,b): return {'added':sorted(b.keys()-a.keys()),'removed':sorted(a.keys()-b.keys()),'changed':sorted(k for k in a if k in b and a[k]!=b[k])}"),
("csv_sum(text, column) that parses CSV text with a header row and returns the sum of the named column as a float. Fields may be quoted and contain commas.",
 "assert csv_sum('name,amt\\n\"Doe, J\",1.5\\nBob,2',"
 "'amt')==3.5\nassert csv_sum('a,b\\n1,2\\n3,4','b')==6.0",
 "import csv,io\ndef csv_sum(t,c): return float(sum(float(r[c]) for r in csv.DictReader(io.StringIO(t))))"),
]
C = [  # (question, test main, reference answer)
("Write a C function int is_palin(const char *s) that returns 1 if s reads the same backwards, else 0.",
 "#include <assert.h>\nint main(void){assert(is_palin(\"level\"));assert(!is_palin(\"ab\"));assert(is_palin(\"\"));return 0;}",
 "#include <string.h>\nint is_palin(const char*s){int n=strlen(s);for(int i=0;i<n/2;i++)if(s[i]!=s[n-1-i])return 0;return 1;}"),
("Write a C function void bubble_sort(int *a, int n) that sorts an array in ascending order.",
 "#include <assert.h>\nint main(void){int a[]={3,-1,2,2,0};bubble_sort(a,5);for(int i=1;i<5;i++)assert(a[i-1]<=a[i]);assert(a[0]==-1&&a[4]==3);bubble_sort(a,0);return 0;}",
 "void bubble_sort(int*a,int n){for(int i=0;i<n;i++)for(int j=1;j<n;j++)if(a[j-1]>a[j]){int t=a[j];a[j]=a[j-1];a[j-1]=t;}}"),
("Write a C function int count_words(const char *s) that counts words separated by any amount of whitespace.",
 "#include <assert.h>\nint main(void){assert(count_words(\"  a bc\\t d\\n\")==3);assert(count_words(\"\")==0);assert(count_words(\"one\")==1);return 0;}",
 "#include <ctype.h>\nint count_words(const char*s){int n=0,in=0;for(;*s;s++){if(isspace((unsigned char)*s))in=0;else if(!in){in=1;n++;}}return n;}"),
("Write a C function int parse_int(const char *s, int *out) that parses a decimal integer with an optional sign, stores it in *out and returns 1, or returns 0 if s is not a valid integer. Don't use atoi.",
 "#include <assert.h>\nint main(void){int v;assert(parse_int(\"-42\",&v)&&v==-42);assert(parse_int(\"7\",&v)&&v==7);assert(!parse_int(\"12x\",&v));assert(!parse_int(\"\",&v));assert(!parse_int(\"-\",&v));return 0;}",
 "int parse_int(const char*s,int*o){int g=1,v=0;if(*s=='-'||*s=='+')g=*s++=='-'?-1:1;if(!*s)return 0;for(;*s;s++){if(*s<'0'||*s>'9')return 0;v=v*10+*s-'0';}*o=g*v;return 1;}"),
("Write a C function unsigned popcount(unsigned x) that returns the number of set bits in x.",
 "#include <assert.h>\nint main(void){assert(popcount(0)==0);assert(popcount(255)==8);assert(popcount(0x80000001u)==2);return 0;}",
 "unsigned popcount(unsigned x){unsigned n=0;for(;x;x&=x-1)n++;return n;}"),
("Write a C function void safe_copy(char *dst, size_t size, const char *src) that copies src into dst, never writes more than size bytes, and always null-terminates when size is not 0.",
 "#include <assert.h>\n#include <string.h>\nint main(void){char b[6]={9,9,9,9,9,9};safe_copy(b,4,\"hello\");assert(!strcmp(b,\"hel\"));assert(b[4]==9);safe_copy(b,5,\"hi\");assert(!strcmp(b,\"hi\"));b[0]=7;safe_copy(b,0,\"x\");assert(b[0]==7);return 0;}",
 "#include <stddef.h>\nvoid safe_copy(char*d,size_t n,const char*s){if(!n)return;while(--n&&*s)*d++=*s++;*d=0;}"),
("Write a C function int max_index(const int *a, int n) that returns the index of the first largest element, or -1 if n is 0.",
 "#include <assert.h>\nint main(void){int a[]={-5,-2,-2,-9};assert(max_index(a,4)==1);assert(max_index(a,0)==-1);return 0;}",
 "int max_index(const int*a,int n){if(n<=0)return -1;int m=0;for(int i=1;i<n;i++)if(a[i]>a[m])m=i;return m;}"),
("Write a C function void to_hex(const unsigned char *in, int n, char *out) that writes n bytes as lowercase hex into out and null-terminates it.",
 "#include <assert.h>\n#include <string.h>\nint main(void){unsigned char a[]={0,15,255};char o[7];to_hex(a,3,o);assert(!strcmp(o,\"000fff\"));to_hex(a,0,o);assert(!o[0]);return 0;}",
 "void to_hex(const unsigned char*i,int n,char*o){for(int k=0;k<n;k++){*o++=\"0123456789abcdef\"[i[k]>>4];*o++=\"0123456789abcdef\"[i[k]&15];}*o=0;}"),
("Write a C function long long power(int base, unsigned exp) that computes base to the power exp without using math.h.",
 "#include <assert.h>\nint main(void){assert(power(2,40)==1099511627776LL);assert(power(-3,3)==-27);assert(power(7,0)==1);return 0;}",
 "long long power(int b,unsigned e){long long r=1;while(e--)r*=b;return r;}"),
("In C, write a function int list_len(struct node *head) that returns the length of a linked list. Define struct node with an int value and a next pointer.",
 "#include <assert.h>\nint main(void){struct node a={0},b={0},c={0};a.next=&b;b.next=&c;c.next=0;assert(list_len(&a)==3);assert(list_len(0)==0);return 0;}",
 "struct node{int value;struct node*next;};\nint list_len(struct node*h){int n=0;for(;h;h=h->next)n++;return n;}"),
]

qs = []
for q, t, ref in PY + C:
    lang = "python" if (q, t, ref) in PY else "c"
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.py" if lang == "python" else "t.c")
        open(p, "w").write(ref + "\n" + t)
        cmd = [sys.executable, "-I", p]
        if lang == "c":
            subprocess.run(["gcc", "-w", "-o", d + "/t", p], check=True)
            cmd = [d + "/t"]
        subprocess.run(cmd, check=True, timeout=20)
    qs.append({"cat": "code", "q": ("Write a Python function " if lang == "python" else "") + q, "lang": lang, "test": t})
json.dump(qs, open(sys.argv[1], "w"), indent=1)
print(f"{len(qs)} tasks, every test passes its reference answer")
