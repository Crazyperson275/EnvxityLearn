import hashlib
import os

projectFolder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# stats.json moves between computers (modal_app.py push/pull), so a teacher inside
# the project is saved relative to it
def savedTeacherPath(path):
    full = os.path.abspath(path)
    if full.startswith(projectFolder + os.sep):
        return os.path.relpath(full, projectFolder).replace(os.sep, "/")
    return path


# Older saves hold the other computer's absolute path: take cfg.transferFrom when
# the saved path ends in it, never a different teacher
def findTeacherPath(saved, transferFrom):
    path = os.path.join(projectFolder, saved)  # An absolute saved path stays as it is
    wanted = transferFrom.replace("\\", "/")
    if not os.path.exists(path) and wanted and saved.replace("\\", "/").endswith("/" + wanted):
        return os.path.join(projectFolder, wanted)
    return path


# sha256 over the files' contents, in the order given. External opponents are
# identified by this, so changing it orphans their saved stats
def hashFiles(*paths):
    digest = hashlib.sha256()
    for path in paths:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()
