# Interactive Model Demo QA

## Write the feature checklist before building

- List every mode the page offers and every feature each mode must support. Treat a mode switch as a whole page change of method, and keep feature parity across modes unless the user accepts a named gap.

- List every control with its full range, its default and the output it changes. Show the full option set the underlying data supports, and label a capped default as a default rather than letting it look like the limit.

- Merge controls that drive the same underlying choice into one control. Two controls for one concept drift apart and leave the user unable to tell which one took effect.

- State which weight version and which post-processing layers each mode runs. Put that identity where the user can see it on the page, so a result can be tied to the exact model that produced it.

## Prove every control changes the output

- Exercise each control at both ends of its range with a real input before calling the page done. Confirm the visible output and any reported counts actually change, especially when a limit is raised above the value the first render produced.

- Include every parameter that affects the result in the result cache key. A cache keyed on only some parameters returns the old output and makes a working control look broken.

- Test the page end to end on the deployed address with an uploaded image. A local preview passing does not prove the deployed assets, model file and routing work together.

- Check background and foreground options against a contrasting backdrop. Offer a light and a dark preview background when edges or borders are part of the result, since a dark border on a dark background cannot be judged.

## Make it usable on a phone

- Test at a phone sized viewport before presenting the page. Open and close every menu and panel, and confirm nothing covers the result or traps the page behind a control bar.

- Give touch interactions large targets and test them by touch sized dragging. Cropping needs corner and edge handles, moving the box from inside, and a live preview that follows the drag.

- Keep sliders responsive while they move. Debounce the recompute, recompute on release, or move the work to a worker, and show progress instead of freezing the page on each step.

- Measure startup and first result time before claiming a speedup. Load large model assets lazily or as cacheable external files rather than inlining them into the page, and report the measured before and after times.

## Show comparisons and layers honestly

- Show every layer when a layer by layer view is asked for. Step through each layer of the selected weight at a readable size, with the layer count matching the architecture, instead of summary cards that skip layers.

- Compare weights on the same input with the same settings. Put the original, each method and each weight where they can be seen together, with statistics computed the same way for each.

- Explain the input, the output and each background or foreground mode beside the visual. Name what enters the network, what each head produces and what post-processing adds after it.

- Keep labels readable at phone width. Enlarge or split a comparison when its text would shrink below reading size, and check the rendered page rather than the source image.

## Available connectors

- Use `muse.connector_search` to find other connectors and `muse.skill_search` to find related skills.

- If nothing here fits, look on the web for a maintained API or MCP server and set it up with [Custom Connectors and MCPs](/opt/muse/skills/custom-connector-setup/SKILL.md), or build a custom connector.

## Websites

- [Netlify](https://www.netlify.com/) for static hosting of a generator or demo page. Carry the chosen site and weight version into `browser.browse` and verify the deployed page loads that version and completes an upload test.

## Alternatives for better results

- Keep a fixed set of test images with known hard cases and rerun them after each change. Comparable inputs make a frontend fix or a weight swap provable instead of impressionistic.

- Ship the comparison view and the product view as separate modes of one page when both are needed. Shared controls and one cache keep the two from drifting into different feature sets.
