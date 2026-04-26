import os

with open("project_audit.txt", "w", encoding="utf-8") as out:
    for folder, dirs, files in os.walk("."):
        level = folder.count("\\")
        indent = "    " * level
        out.write(f"{indent}{folder}\n")

        for file in files:
            path = os.path.join(folder, file)
            out.write(f"{indent}    {file}\n")