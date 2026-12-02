import React from "react";
import { Clipboard, FileImage, ImagePlus, UserRound } from "lucide-react";
import * as DropdownMenu from "@radix-ui/react-dropdown-menu";
import { useQuery } from "@tanstack/react-query";
import { fetchDemoFile, fetchDemoSamples, type DemoSample } from "../api/client";

type Props = {
  onFile: (file: File) => void;
  onSelfie: (file: File | null) => void;
  selfie: File | null;
};

export default function UploadBench({ onFile, onSelfie, selfie }: Props) {
  const [dragging, setDragging] = React.useState(false);
  const inputRef = React.useRef<HTMLInputElement>(null);
  const selfieRef = React.useRef<HTMLInputElement>(null);
  const samples = useQuery({ queryKey: ["demo-samples"], queryFn: fetchDemoSamples });

  React.useEffect(() => {
    const paste = (event: ClipboardEvent) => {
      const file = Array.from(event.clipboardData?.files ?? []).find((item) => item.type.startsWith("image/"));
      if (file) onFile(file);
    };
    window.addEventListener("paste", paste);
    return () => window.removeEventListener("paste", paste);
  }, [onFile]);

  return (
    <section className="panel p-4" aria-labelledby="upload-heading">
      <div className="mb-3 flex items-start justify-between gap-4">
        <div>
          <p className="eyebrow">New examination</p>
          <h2 id="upload-heading" className="mt-1 text-[17px] font-semibold">Place a document on the bench</h2>
        </div>
        <Clipboard size={18} aria-label="Paste from clipboard" className="text-[#5B6675]" />
      </div>
      <button
        className={`drop-target flex min-h-[132px] w-full flex-col items-center justify-center gap-2 rounded-md p-5 text-center ${dragging ? "is-dragging" : ""}`}
        onClick={() => inputRef.current?.click()}
        onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => { event.preventDefault(); setDragging(false); const file = event.dataTransfer.files[0]; if (file) onFile(file); }}
      >
        <FileImage size={25} className="text-[#3E5C8A]" />
        <span className="text-[15px] font-semibold">Drop, paste, or choose an image</span>
        <span className="text-[13px] text-[#5B6675]">PNG, JPEG, or WebP up to 10 MiB</span>
      </button>
      <input ref={inputRef} className="hidden" type="file" accept="image/png,image/jpeg,image/webp" onChange={(event) => { const file = event.target.files?.[0]; if (file) onFile(file); }} />
      <div className="mt-3 flex flex-wrap gap-2">
        <DropdownMenu.Root>
          <DropdownMenu.Trigger className="instrument-button"><ImagePlus size={16} /> Try a sample</DropdownMenu.Trigger>
          <DropdownMenu.Portal>
            <DropdownMenu.Content className="z-30 min-w-48 rounded-md border border-[#D5D9DE] bg-white p-1 shadow-lg">
              {samples.data?.samples.filter((sample) => ["genuine", "text_replaced", "photo_replaced", "blurry_genuine"].includes(sample.name)).map((sample) => (
                <DropdownMenu.Item key={sample.name} className="cursor-pointer rounded px-3 py-2 text-[14px] outline-none hover:bg-[#ECEEF0]" onSelect={async () => onFile(await fetchDemoFile(sample))}>
                  {sample.name.replaceAll("_", " ")}
                </DropdownMenu.Item>
              ))}
              {!samples.data && <DropdownMenu.Item disabled className="px-3 py-2 text-[13px] text-[#5B6675]">Loading samples…</DropdownMenu.Item>}
            </DropdownMenu.Content>
          </DropdownMenu.Portal>
        </DropdownMenu.Root>
        <button className="instrument-button" onClick={() => selfieRef.current?.click()}><UserRound size={16} /> {selfie ? "Selfie attached" : "Add reference selfie"}</button>
        <input ref={selfieRef} className="hidden" type="file" accept="image/png,image/jpeg,image/webp" onChange={(event) => onSelfie(event.target.files?.[0] ?? null)} />
      </div>
      <p className="mt-3 text-[13px] leading-5 text-[#5B6675]">
        A reference selfie is optional. It lets the face module compare the document portrait with the person presenting it; it is not required for document-only checks.
      </p>
    </section>
  );
}

