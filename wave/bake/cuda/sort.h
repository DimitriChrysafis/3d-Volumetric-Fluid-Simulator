#pragma once
#include "base.h"

struct CountBlocks {
    Params p;const Water* w;uint* counts;
    GPU void operator()(uint i) const {
        i3 n=toI(floor(position(w[i])+.5f));
        add(counts+blockId(n>>2,p),1u);
    }
};

struct Scatter {
    Params p;const Water* w;const Motion* m;Water* w2;Motion* m2;uint* cursor;
    GPU void operator()(uint i) const {
        i3 n=toI(floor(position(w[i])+.5f));
        uint k=add(cursor+blockId(n>>2,p),1u);
        w2[k]=w[i];
        m2[k]=m[i];
    }
};

struct ClearBlocks {
    static constexpr uint lanes=64;
    struct Local {int pad;};
    Speed* grid;const uint* list;
    template<class L> GPU void operator()(uint g,Local&,L each) const {
        uint b=list[g];
        each([&](uint j) {
            Speed& s=grid[b*64+j];
            s.v=0;
            s.dv=0;
        });
    }
};
