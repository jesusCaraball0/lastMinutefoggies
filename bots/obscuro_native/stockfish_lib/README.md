# In-process Stockfish 14

`sf_api.cpp` is added to the Stockfish 14 sources by `make_submission.py`,
which also adds `InlineSearch` to `thread.h`/`thread.cpp` (`SF_LIB_PATCHES`).
`build.sh` compiles every object with `-fPIC -fvisibility=hidden` and links
`bin/libsf.so` beside `bin/stockfish`. The Rust evaluator (`obscuro_sf.rs`)
loads a private copy of the library per engine when `libsf.so` sits next to
the Stockfish binary (`OBSCURO_SF_INPROC=0` keeps the UCI process).
