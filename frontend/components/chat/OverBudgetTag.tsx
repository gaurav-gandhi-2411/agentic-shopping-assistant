/** Marks a card that costs more than the budget the shopper stated (set by the server: ItemSummary.over_budget). */
export function OverBudgetTag() {
  return (
    <span className="inline-block w-fit rounded-sm border border-border px-1 py-0.5 text-[10px] font-semibold leading-none text-foreground">
      Over budget
    </span>
  )
}
