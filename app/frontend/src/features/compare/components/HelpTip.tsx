import { Info } from "lucide-react";
import { Tooltip } from "../../../components/Tooltip";

export function HelpTip({ label }: { label: string }) {
  return (
    <Tooltip label={label} placement="right">
      <button type="button" className="field__info" aria-label={label}>
        <Info size={13} aria-hidden="true" />
      </button>
    </Tooltip>
  );
}
