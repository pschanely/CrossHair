#ifndef _COVERAGE_TRACER_H
#define _COVERAGE_TRACER_H

#include "structmember.h"

#include <Python.h>

#define RET_OK               0
#define RET_ERROR           -1
#define RET_DISABLE_TRACING  1

typedef int BOOL;
#define FALSE   0
#define TRUE    1


#define DEFINE_VEC(N, T, INITNAME, PUSHNAME) \
typedef struct N {int count; int capacity; T * items;} N ; \
void INITNAME (N * vec, int cap) \
{ \
    vec->count = 0; \
    vec->capacity = cap; \
    vec->items = PyMem_Malloc(sizeof(T) * cap); \
    memset(vec->items, 0, sizeof(T) * cap); \
} \
int PUSHNAME (N * vec, T item) \
{ \
    int count = vec->count; \
    int capacity = vec->capacity; \
    T* items = vec->items; \
    if (count >= capacity) \
    { \
        size_t halfsize = sizeof(T) * capacity; \
        int new_capacity = capacity * 2; \
        items = PyMem_Realloc(vec->items, halfsize << 1); \
        if (items == NULL) \
        { \
            return RET_ERROR; \
        } \
        vec->capacity = new_capacity; \
        memset(((unsigned char *) items) + halfsize, 0, halfsize); \
        vec->items = items; \
    } \
    items[count] = item; \
    vec->count++; \
    return RET_OK; \
}

typedef struct HandlerTable {
    PyObject * entries[256];
    BOOL use_c_trace_op[256];
} HandlerTable;


typedef struct FrameNextIandCallback {
    PyFrameObject* frame;
    int expected_i;
    PyObject* callback;
} FrameNextIandCallback;


typedef struct CodeAndStacks {
    PyCodeObject* code_obj;
    int64_t *stacks;
} CodeAndStacks;


DEFINE_VEC(FrameNextIandCallbackVec, FrameNextIandCallback, init_framecbvec, push_framecb);
DEFINE_VEC(ModuleVec, PyObject*, init_modulevec, push_module);
DEFINE_VEC(TableVec, HandlerTable, init_tablevec, push_table_entry)

typedef struct CTracer {
    PyObject_HEAD
    ModuleVec modules;
    TableVec handlers;
    FrameNextIandCallbackVec postop_callbacks;
    PyObject *selfless_callable_types;
    PyObject *normal_callable_types;
    PyObject *untracable_type;
    PyObject *null_pointer;
    BOOL enabled;
    BOOL handling;
    BOOL trace_all_opcodes;
    int thread_id;
    int monitoring_tool_id;
    PyObject *set_local_events;
    int local_events;
    PyObject *deadline_check;
    int deadline_check_countdown;
    BOOL deadline_check_due;
} CTracer;

extern PyTypeObject CTracerType;

typedef struct TraceSwap {
    PyObject_HEAD
    BOOL noop;
    BOOL disabling;
    PyObject* tracer;
} TraceSwap;

extern PyTypeObject TraceSwapType;

extern const uint8_t _ch_TRACABLE_INSTRUCTIONS[256];

#endif /* _COVERAGE_TRACER_H */
