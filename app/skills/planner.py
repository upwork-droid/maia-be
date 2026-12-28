"""What the skills that plan share (17 Dec 2026): the planner's list of tools and its settings are built from the tools' own files
(base.Tool), a plan that can't run is sent back once with the reasons, and the steps run in waves, every step whose inputs are ready
at the same time. What a reference between steps means, the checks on a whole plan and the opening instructions are each skill's
own (complex mode's groups of MEPs, the post's rows of comments)."""
import asyncio
import json


def tools_text(tools):
    """The planner's list of tools: each tool's description, as written in its file."""
    return "Tools: " + "; ".join(t.description for t in tools) + ". "


def step_props(tools, store, order, own=None):
    """A step's settings, in `order`: each from the skill's own (id, tool …) or the first tool that has it, with its allowed values
    from the data."""
    own = own or {}
    props = {}
    for f in order:
        make = own.get(f) or next(t.fields[f] for t in tools if f in t.fields)
        props[f] = make(store)
    return props


def plan_schema(step):
    """{"steps": [step, …]} for one step schema, or a list of them (one per tool: a step has only its own tool's settings)."""
    items = step if isinstance(step, dict) else {"anyOf": list(step)}
    return {"type": "object", "additionalProperties": False, "required": ["steps"],
            "properties": {"steps": {"type": "array", "items": items}}}


def object_schema(props):
    return {"type": "object", "additionalProperties": False, "required": list(props), "properties": props}


def send_back(msgs, plan, problems):
    """The conversation with the plan and what is wrong with it: the planner writes the whole plan again, once."""
    return msgs + [{"role": "assistant", "content": json.dumps({"steps": plan}, ensure_ascii=False)},
                   {"role": "user", "content": "This plan can't run yet:\n- " + "\n- ".join(problems) + "\nWrite the whole plan again."}]


async def run_waves(todo, ready, one, out_of_time, stop):
    """Run [(k, step)] in waves: every step ready(step) runs at once, then the next wave (references only point back, so each wave
    makes progress). Before each wave: out of time, or nothing ready (a step behind one that failed) -> stop(why, the steps left)."""
    while todo:
        if out_of_time():
            stop("time", todo)
            return
        now = [(k, s) for k, s in todo if ready(s)]
        if not now:
            stop("blocked", todo)
            return
        await asyncio.gather(*(one(k, s) for k, s in now))
        todo = [(k, s) for k, s in todo if (k, s) not in now]
