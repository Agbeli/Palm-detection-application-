import setuptools

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()


__version__ = "0.0.0"

REPO_NAME = "Palm-tree-detection-Application"
AUTHOR_NAME = "Agbeli"
AUTHOR_EMAIL = "agbeliemmanuel@gmail.com"
GITHUB_USER_NAME = "Agbeli"
SRC_REPO = "palmTreesCounter"


setuptools.setup(
    name=SRC_REPO,
    version=__version__,
    author=AUTHOR_NAME,
    author_email=AUTHOR_EMAIL,
    description="An object detection python package for counting the number of palm trees in an image.",
    long_description=long_description,
    long_description_content="text/markdown",
    url=f"https://github.com/{GITHUB_USER_NAME}/{REPO_NAME}",
    project_urls={
        "Bug Tracker": f"https://github.com/{GITHUB_USER_NAME}/{REPO_NAME}/issues",
    },
    package_dir={"": "src"},
    packages=setuptools.find_packages(where="src")
)