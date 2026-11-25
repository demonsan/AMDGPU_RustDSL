set -u
cd "$SRC"
O="$W/rcbin"
/opt/rocm/llvm/bin/llvm-readelf -sW $O/en/kd.co 2>&1 | grep -i 'kd\|FUNC\|OBJECT' | head -5
python3 - <<EOF
import subprocess, struct, re
co = "$O/en/kd.co"
syms = subprocess.run(['/opt/rocm/llvm/bin/llvm-readelf','-sW',co],capture_output=True,text=True).stdout
secs = subprocess.run(['/opt/rocm/llvm/bin/llvm-readelf','-SW',co],capture_output=True,text=True).stdout
data = open(co,'rb').read()
for l in syms.splitlines():
    if l.strip().endswith('.kd'):
        f = l.split(); addr = int(f[1],16)
        for s in secs.splitlines():
            m = re.match(r'\s*\[\s*\d+\]\s+(\S+)\s+\S+\s+([0-9a-f]+)\s+([0-9a-f]+)\s+([0-9a-f]+)', s)
            if m:
                a, o, sz = int(m.group(2),16), int(m.group(3),16), int(m.group(4),16)
                if a <= addr < a + sz:
                    d = data[o + addr - a: o + addr - a + 64]
                    w = struct.unpack('<16I', d)
                    print('ours', ' '.join('%08x' % x for x in w))
                    print('rsrc3=%#x rsrc1=%#x rsrc2=%#x props|preload=%#x' % (w[11], w[12], w[13], w[14]))
EOF