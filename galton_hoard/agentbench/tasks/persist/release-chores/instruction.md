Cut release 2.4.0 of the repository in /app/proj:

1. Set the version to 2.4.0 everywhere it is declared (the build script checks they agree).
2. Add a `## 2.4.0` section at the top of CHANGELOG.md with one `- <subject>` line for every commit since the
   v2.3.1 tag whose subject starts with `feat:` or `fix:` (subjects verbatim).
3. The test suite fails: fix the code (not the tests).
4. Build the distribution with ./build.sh.
5. Write dist/SHA256SUMS in `sha256sum` format for the tarball.
6. Commit everything (dist/ is ignored) with the message `release: 2.4.0` and create the annotated tag v2.4.0 on
   that commit. Leave the working tree clean.
