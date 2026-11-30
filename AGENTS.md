## Style

### Planning

Please track progress and deferred work using `plan.md` at the root of 
the repo. This should be treated as human-readable (see "Documentation" 
below). Each plan item should consist of a status, a vague summary, and 
maybe a cross-reference or two. You may record repo conventions in 
`plan.md`, e.g. what goes where. Please treat `plan.md` as a living 
document; keep it up-to-date and delete completed plan items. Other 
files and filenames should not refer to the plan, as such references 
will go stale.

### Keeping records

I have noticed that you love to keep detailed records, especially of 
progress, of decisions, of measurements, of methods, of past mistakes, 
and of logic that you worked out. This is a good habit and I want to 
enable it. However, it is often in conflict with human readability. Bad 
places to keep detailed records include comments, code documentation, 
design documentation, or any other file intended for human readers (see 
"Documentation" below).

A good place to keep records is in an `agent-log.md` file. You may 
create such a file anywhere you like, and you may version-control it. 
The contents of these files is your own business; you may add or delete 
anything you like without permission. I will never look at these files. 
I suggest you write in a way that can be navigated using `grep`, e.g. 
quoting filenames, program identifiers, or design or plan items, but it 
is up to you. Remember to check for such records later when you need 
them.

### Code

On the whole I like your default coding style. I generally like the 
style of tools such as `rustfmt` and `clippy`, as you do, but they are 
not infallible. Their main flaws in my opinion are that they do not make 
good use of screen area and they do not optimise for refactoring.

Please fix compiler and linter warnings, or suppress them with an 
explanation of your decision. These warnings have value but they are not 
infallible. Use your judgement.

Wrap comments and text at 80 columns but allow lines of code up to 120.

If a statement fits on a line, consider writing it on a line. The 
motivation is to make good use of the screen area. I like the following 
examples:

```rust
    pub fn len(&self) { self.0.len() }
```

```rust
    if something { continue; }
```

I value modularity. Please carefully design the public API of every type 
and module, considering the point of view of its audience. Err on the 
side of making things private, read-only, or otherwise safe. Please do 
not access private APIs except within the same item and its test code.

When importing items, optimise for later refactoring. I think these 
cases are good practice, in that they don't require much editing:

- Import named public items from another package (crate, wheel, whatever).
- Import named public items from the root of the current package.
- Import named private or public items from `super`, but not from
  `super::super`.
- Import named public items from a module already imported.

Importing `*` is convenient and readable but runs a risk of namespace 
collisions. I think these cases are good practice:

- Import `*` from a module named `prelude`.
- Import `*` in a test module from the module under test.
- Import `*` in local scope from an enumeration.

To avoid namespace collisions, consider importing modules, not their 
members. For example, import `std::fmt` and then refer to `fmt::Debug`, 
`fmt::Error` etc. This is a case-by-case policy decision, but it often 
works for modules in `std`.

I value type safety. Please try to use types:

- to enforce API contracts;
- to replace tests;
- to replace documentation.

I value careful error handling, but only in library code. In stand-alone 
scripts, please just panic. In application code, and in general for 
errors that can't usefully be handled, please use generic error types 
such as `anyhow::Error`. In error cases you believe are unreachable, 
please panic. When deciding whether an error case is reachable, assume 
that the unit tests pass (and write useful tests). The motivation is to 
keep the error-handling code as short as possible, but no shorter.

Please avoid special cases, if possible. Please prefer designs where 
every case is accepted and handled uniformly. If you find code that 
makes a special case, check whether the special behaviour differs from 
the general behaviour. If it does not differ, delete the code. If it 
does differ, ensure that the design decision is sensible.

Please avoid over-engineering. Please delete, specialise or simplify 
code that does not serve a requirement. Ask if you are unsure.

Please choose dependencies carefully. I prefer dependencies that are 
focused, popular, mature, and well-written, and that bring to the table 
expertise, experience and maintenance that we would struggle to provide 
ourselves. Please consider supply-chain threats and bitrot. In some 
cases, writing our own solution is preferable, especially if it's just a 
few dozen lines. Ask if you are unsure. If an external dependency is 
desirable but a suitable one does not exist, please consider starting a 
project to write one. I would like to discuss such cases.

Please avoid prematurely optimising for performance, especially if it 
conflicts with other priorities. Such optimisations are desirable only 
with evidence of benefit and in service of a requirement. Optimising for 
simplicity and correctness, in contrast, is generally desirable.

### Documentation

Writing for humans requires care and empathy, because humans are not 
capable of reading large quantities of detailed information, as you are.

If you are writing documentation for some part of a software project, 
you may assume that a human reader has read the documentation of the 
enclosing structures only. This starts with the `README.md` file of the 
whole project, then those of enclosing directories, the docstrings of 
enclosing modules, of the current source file, and so on. Let's call 
this the "human reader's path", imagining that the reader followed a 
trail of breadcrumbs until finally they found the item you are currently 
editing. If that small amount of context (logarithmic in the size of the 
project) is insufficient to understand what you want to write, then your 
writing will likely not be understood.

You have a number of strategies that will help humans but not 
inconvenience an AI reader:

- If you want to write something for AI agents only (i.e. not for 
humans) you can write it in an `agent-log.md` file. Humans can then 
simply skip it, while AI agents can find it e.g. using `grep`.

- If you want to assume that the reader understands a module-level or 
project-level concept, you can ensure that the necessary explanation is 
in module-level or project-level documentation. Use this strategy 
sparingly, as it lengthen's the human reader's path. However, it is a 
better strategy than explaining the concept in every place that it is 
needed. It is a good strategy if the concept is reused a lot.

- You can write a detailed explanation in a file off the human reader's 
path. In the human reader's path, write only a summary and a 
cross-reference. The summary can be vague, and possibly even 
pedantically incorrect, in order to keep it short. The purpose of the 
summary is to help the reader to decide whether or not they want to 
follow the cross-reference. This is a good strategy for recording design 
decisions and experimental results, for example.


## This file

If you would like to make any edits to this file, e.g. to add to the 
"quirks" section or to document your preferred workflow, please ask me 
to do it. I would like to make this file useful to you.
