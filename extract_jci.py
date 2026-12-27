"""Read the legacy JCI rows from the gh-pages tarball in the source directory."""
import io
import tarfile

with tarfile.open('pystock.tar.gz','r|gz') as archive, open('jci.csv','wb') as result:
    for f in archive:
        if not f.isfile() or not f.name.endswith('.tar.gz') or f.name.split('/')[-1][:8]>'20160915':
            continue
        with tarfile.open(fileobj=io.BytesIO(archive.extractfile(f).read()),mode='r:gz') as t:
            for g in t:
                if g.name.endswith('prices.csv'):
                    for line in t.extractfile(g):
                        if line.startswith(b'JCI,'):
                            result.write(line)
